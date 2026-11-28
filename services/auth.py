"""Firebase Authentication helpers for protected Flask API routes."""

import os
from functools import wraps

from flask import g, jsonify, request
import structlog

from models.db import _get_db

logger = structlog.get_logger()


def auth_required() -> bool:
    """Return whether production authentication is enabled."""
    return os.getenv("REQUIRE_AUTH", "false").lower() == "true"


def _verify_token(token: str) -> dict | None:
    if not token:
        return None
    try:
        # _get_db initializes the Firebase Admin app from the configured
        # service-account credentials. Auth verification does not use
        # Firestore and no user data is written by this helper.
        if _get_db() is None:
            return None
        from firebase_admin import auth

        claims = auth.verify_id_token(token, check_revoked=True)
        if os.getenv("REQUIRE_VERIFIED_EMAIL", "true").lower() == "true" \
                and not claims.get("email_verified", False):
            return None
        return {
            "uid": claims.get("uid"),
            "email": claims.get("email", ""),
            "email_verified": claims.get("email_verified", False),
        }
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
    """Protect a JSON API endpoint while keeping local development usable."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if user is None:
            return jsonify({
                "error": "Authentication required. Sign in with your email and password."
            }), 401
        g.current_user = user
        return view(*args, **kwargs)

    return wrapped
