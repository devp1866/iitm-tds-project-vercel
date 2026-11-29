"""Firebase Authentication helpers for protected Flask API routes."""

import hashlib
import os
import secrets
import threading
import time
from functools import wraps

from flask import g, jsonify, request, session
import structlog

from models.db import _get_db

logger = structlog.get_logger()


def auth_required() -> bool:
    """Return whether production authentication is enabled."""
    return os.getenv("REQUIRE_AUTH", "false").lower() == "true"


def allow_guest_demo() -> bool:
    """Return whether unsigned-in visitors may analyze the canonical demo CSV."""
    return os.getenv("ALLOW_GUEST_DEMO", "true").lower() == "true"


def get_or_create_guest_uid() -> str:
    """Return or allocate a per-session guest identifier for demo CSV isolation."""
    guest_uid = session.get("guest_uid")
    if not isinstance(guest_uid, str) or not guest_uid.startswith("guest-"):
        guest_uid = f"guest-{secrets.token_hex(8)}"
        session["guest_uid"] = guest_uid
    return guest_uid


def grant_guest_demo_job(job_id: str) -> None:
    """Authorize the current browser session to read/chat/export this demo job."""
    jobs = list(session.get("demo_jobs") or [])
    if job_id not in jobs:
        jobs.append(job_id)
    session["demo_jobs"] = jobs[-10:]


def _resolve_guest_demo_user(view_kwargs: dict) -> dict | None:
    """Allow an unsigned-in guest session to access ONLY its own demo job."""
    if not allow_guest_demo() or request.path.startswith("/api/v1/"):
        return None
    guest_uid = session.get("guest_uid")
    demo_jobs = session.get("demo_jobs") or []
    if not guest_uid or not demo_jobs:
        return None
    job_id = view_kwargs.get("job_id")
    if not job_id and request.is_json:
        body = request.get_json(silent=True) or {}
        job_id = body.get("job_id")
    if job_id and job_id in demo_jobs:
        return {
            "uid": guest_uid,
            "email": "",
            "email_verified": False,
            "auth_type": "guest_demo",
        }
    return None


_TOKEN_CACHE: dict[str, tuple[float, dict]] = {}
_TOKEN_CACHE_LOCK = threading.Lock()
_TOKEN_CACHE_MAX = 512


def _verify_token(token: str, check_revoked: bool | None = None) -> dict | None:
    if not token:
        return None
    if check_revoked is None:
        check_revoked = os.getenv("FIREBASE_CHECK_REVOKED", "false").lower() == "true"

    cache_key = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = time.time()
    if not check_revoked:
        with _TOKEN_CACHE_LOCK:
            cached = _TOKEN_CACHE.get(cache_key)
            if cached and cached[0] > now:
                return dict(cached[1])
            if cached:
                _TOKEN_CACHE.pop(cache_key, None)

    try:
        # _get_db initializes the Firebase Admin app from the configured
        # service-account credentials. Auth verification does not use
        # Firestore and no user data is written by this helper.
        if _get_db() is None:
            return None
        from firebase_admin import auth

        claims = auth.verify_id_token(token, check_revoked=check_revoked)
        if os.getenv("REQUIRE_VERIFIED_EMAIL", "true").lower() == "true" \
                and not claims.get("email_verified", False):
            return None
        resolved = {
            "uid": claims.get("uid"),
            "email": claims.get("email", ""),
            "email_verified": claims.get("email_verified", False),
        }
        if not check_revoked:
            exp = float(claims.get("exp") or (now + 60))
            ttl = min(60.0, max(0.0, exp - now))
            if ttl > 1.0:
                with _TOKEN_CACHE_LOCK:
                    if len(_TOKEN_CACHE) >= _TOKEN_CACHE_MAX:
                        _TOKEN_CACHE.clear()
                    _TOKEN_CACHE[cache_key] = (now + ttl, dict(resolved))
        return resolved
    except Exception as exc:
        logger.info("firebase_token_rejected", reason=str(exc)[:120])
        return None


def current_user() -> dict | None:
    """Resolve the Firebase user or scoped v1 API key owner from Authorization bearer token."""
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer":
        token = ""
    token = token.strip()

    if token.startswith("auto_"):
        from models.repositories import api_keys_repo
        key_record = api_keys_repo.verify_key(token)
        if key_record:
            return {
                "uid": key_record["owner_id"],
                "email": "",
                "email_verified": True,
                "auth_type": "api_key",
                "scopes": key_record.get("scopes", []),
                "workspace_id": key_record.get("workspace_id"),
            }
        return None

    user = _verify_token(token)
    if user:
        return user
    if not auth_required():
        return {"uid": "local-dev", "email": "local@autolysis.dev", "email_verified": True}
    return None


def require_auth(view):
    """Protect a JSON API endpoint while allowing session-bound guest demo jobs."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if user is None:
            user = _resolve_guest_demo_user(kwargs)
        if user is None:
            return jsonify({
                "error": "Authentication required. Sign in with your email and password."
            }), 401
        g.current_user = user
        return view(*args, **kwargs)

    return wrapped
