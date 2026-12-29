"""
services/storage.py — Object Storage (S3-Compatible & Local Fallback) + Signed Tokens

Supports Cloudflare R2, OCI Object Storage, and any S3-compatible endpoint using
standard-library AWS Signature Version 4 (HMAC-SHA256) over HTTPS + `requests`,
avoiding heavy SDK bloat (e.g. boto3) on 512 MB RAM hosts.

When ENABLE_PERSISTENT_STORAGE is false (default on Render free tier), the
repository safely uses bounded local-disk storage and never sends bytes externally.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import os
import re
import time
from urllib.parse import parse_qsl, quote, urlsplit

import requests
import structlog

logger = structlog.get_logger()

_S3_TIMEOUT_S = 15
_S3_MAX_ATTEMPTS = 2
_RETRYABLE_STATUS = {500, 502, 503, 504}
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _signing_secret() -> bytes:
    secret = (os.getenv("SECRET_KEY") or "").strip()
    if not secret:
        if os.getenv("REQUIRE_AUTH", "false").strip().lower() == "true":
            raise RuntimeError("SECRET_KEY must be set when REQUIRE_AUTH=true.")
        secret = "dev-secret-key-change-in-prod"
    return secret.encode("utf-8")


def _local_root() -> str:
    root = (os.getenv("STORAGE_LOCAL_DIR") or "").strip() or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "tmp_storage"
    )
    os.makedirs(root, exist_ok=True)
    return root


def _safe_key(object_key: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._/-]+", "_", str(object_key or "")).lstrip("/.")
    while ".." in clean:
        clean = clean.replace("..", "_")
    clean = re.sub(r"/+", "/", clean)
    return clean or "object.bin"


def _uri_encode(value: str, encode_slash: bool = True) -> str:
    safe = "-_.~" if encode_slash else "-_.~/"
    return quote(value, safe=safe)


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sign_s3_request(
    method: str,
    url: str,
    headers: dict[str, str] | None,
    payload_hash: str,
    access_key: str,
    secret_key: str,
    region: str,
    service: str = "s3",
    amz_date: str | None = None,
) -> dict[str, str]:
    """Compute AWS Signature Version 4 headers for an HTTP request.

    Follows the official SigV4 specification (canonical URI, sorted query params,
    canonical headers, SHA-256 payload digest, and HMAC-SHA256 signing key chain).
    Returns a new headers dict ready for ``requests.request`` without mutating input.
    """
    parsed = urlsplit(url)
    host = parsed.netloc
    now_str = amz_date or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now_str[:8]

    out_headers: dict[str, str] = {}
    for k, v in (headers or {}).items():
        out_headers[k] = str(v)

    lower_map: dict[str, str] = {k.lower(): " ".join(str(v).strip().split()) for k, v in out_headers.items()}
    lower_map["host"] = host
    lower_map["x-amz-content-sha256"] = payload_hash
    lower_map["x-amz-date"] = now_str

    sorted_keys = sorted(lower_map.keys())
    canonical_headers = "".join(f"{k}:{lower_map[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)

    path = parsed.path or "/"
    canonical_uri = _uri_encode(path, encode_slash=False)

    query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
    canonical_query = "&".join(
        f"{_uri_encode(k)}={_uri_encode(v)}"
        for k, v in sorted(query_pairs, key=lambda kv: (kv[0], kv[1]))
    )

    canonical_request = "\n".join([
        method.upper(),
        canonical_uri,
        canonical_query,
        canonical_headers,
        signed_headers,
        payload_hash,
    ])
    req_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()

    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        now_str,
        credential_scope,
        req_hash,
    ])

    k_date = _hmac_sha256(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    auth_header = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )

    out_headers["x-amz-content-sha256"] = payload_hash
    out_headers["x-amz-date"] = now_str
    out_headers["Authorization"] = auth_header
    return out_headers


class StorageRepository:
    """Object storage abstraction supporting local disk and S3-compatible R2 / OCI."""

    def __init__(self):
        self.bucket = os.getenv("STORAGE_BUCKET", "").strip()
        self.endpoint = os.getenv("STORAGE_ENDPOINT_URL", "").strip()
        self.region = os.getenv("STORAGE_REGION", "auto").strip() or "auto"
        self.access_key = os.getenv("STORAGE_ACCESS_KEY_ID", "").strip()
        self.secret_key = os.getenv("STORAGE_SECRET_ACCESS_KEY", "").strip()
        self.force_path_style = os.getenv("STORAGE_FORCE_PATH_STYLE", "true").strip().lower() != "false"
        self.allow_insecure_http = os.getenv("STORAGE_ALLOW_INSECURE_HTTP", "false").strip().lower() == "true"

    def _persistent_enabled(self) -> bool:
        return os.getenv("ENABLE_PERSISTENT_STORAGE", "false").strip().lower() == "true"

    @property
    def backend_name(self) -> str:
        # Stay on local-disk when persistent storage is disabled even if bucket/endpoint vars exist.
        if self._persistent_enabled() and self.bucket and self.endpoint:
            return "s3-compatible"
        return "local-disk"

    def _s3_url(self, key: str) -> str:
        endpoint = self.endpoint.rstrip("/")
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"https", "http"}:
            raise ValueError("STORAGE_ENDPOINT_URL must start with https://.")
        if parsed.scheme == "http" and not self.allow_insecure_http:
            raise ValueError("STORAGE_ENDPOINT_URL must use HTTPS (set STORAGE_ALLOW_INSECURE_HTTP=true only for local tests).")
        if self.force_path_style:
            return f"{endpoint}/{_uri_encode(self.bucket)}/{_uri_encode(key, encode_slash=False)}"
        return f"{parsed.scheme}://{self.bucket}.{parsed.netloc}/{_uri_encode(key, encode_slash=False)}"

    def _s3_request(
        self,
        method: str,
        object_key: str,
        data: bytes | None = None,
        content_type: str | None = None,
    ) -> requests.Response:
        if not (self.access_key and self.secret_key):
            raise RuntimeError("STORAGE_ACCESS_KEY_ID and STORAGE_SECRET_ACCESS_KEY are required for S3-compatible storage.")
        key = _safe_key(object_key)
        url = self._s3_url(key)
        payload = data if data is not None else b""
        payload_hash = hashlib.sha256(payload).hexdigest() if payload else EMPTY_SHA256
        base_headers: dict[str, str] = {}
        if content_type:
            base_headers["Content-Type"] = content_type
        signed_headers = sign_s3_request(
            method=method,
            url=url,
            headers=base_headers,
            payload_hash=payload_hash,
            access_key=self.access_key,
            secret_key=self.secret_key,
            region=self.region,
        )

        last_exc: Exception | None = None
        for attempt in range(_S3_MAX_ATTEMPTS):
            try:
                resp = requests.request(
                    method=method,
                    url=url,
                    headers=signed_headers,
                    data=payload if method.upper() == "PUT" else None,
                    timeout=_S3_TIMEOUT_S,
                )
                if resp.status_code in _RETRYABLE_STATUS and attempt + 1 < _S3_MAX_ATTEMPTS:
                    time.sleep(0.5)
                    continue
                return resp
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt + 1 < _S3_MAX_ATTEMPTS:
                    time.sleep(0.5)
                    continue
                raise
        raise RuntimeError(f"S3 request failed after retries: {last_exc}")

    def put_object(self, object_key: str, data: bytes, content_type: str = "application/octet-stream") -> dict:
        """Persist bytes by key and return safe storage metadata."""
        key = _safe_key(object_key)
        if self.backend_name == "s3-compatible":
            resp = self._s3_request("PUT", key, data=data, content_type=content_type)
            if resp.status_code not in (200, 201, 204):
                logger.error("storage_s3_put_failed", status=resp.status_code, key=key)
                raise RuntimeError(f"Object storage PUT failed with HTTP {resp.status_code}.")
            logger.info("storage_put", backend="s3-compatible", key=key, bytes=len(data))
            return {"key": key, "bytes": len(data), "backend": "s3-compatible"}

        dest = os.path.join(_local_root(), key.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as handle:
            handle.write(data)
        logger.info("storage_put", backend="local-disk", key=key, bytes=len(data))
        return {"key": key, "bytes": len(data), "backend": "local-disk"}

    def get_object(self, object_key: str) -> bytes | None:
        key = _safe_key(object_key)
        if self.backend_name == "s3-compatible":
            resp = self._s3_request("GET", key)
            if resp.status_code == 404:
                return None
            if resp.status_code != 200:
                logger.error("storage_s3_get_failed", status=resp.status_code, key=key)
                raise RuntimeError(f"Object storage GET failed with HTTP {resp.status_code}.")
            return resp.content

        dest = os.path.join(_local_root(), key.replace("/", os.sep))
        if not os.path.exists(dest):
            return None
        with open(dest, "rb") as handle:
            return handle.read()

    def delete_object(self, object_key: str) -> bool:
        key = _safe_key(object_key)
        if self.backend_name == "s3-compatible":
            resp = self._s3_request("DELETE", key)
            if resp.status_code == 404:
                return False
            if resp.status_code not in (200, 204):
                logger.error("storage_s3_delete_failed", status=resp.status_code, key=key)
                return False
            logger.info("storage_delete", backend="s3-compatible", key=key)
            return True

        dest = os.path.join(_local_root(), key.replace("/", os.sep))
        if os.path.exists(dest):
            os.remove(dest)
            logger.info("storage_delete", backend="local-disk", key=key)
            return True
        return False

    def create_signed_token(self, object_key: str, ttl_seconds: int = 900) -> str:
        """Generate an expiring HMAC-SHA256 token authorizing read of ``object_key``."""
        key = _safe_key(object_key)
        expires = int(time.time()) + max(60, int(ttl_seconds))
        payload = f"{key}:{expires}"
        sig = hmac.new(_signing_secret(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{expires}.{sig}"

    def verify_signed_token(self, object_key: str, token: str) -> bool:
        """Verify token signature and expiry."""
        try:
            exp_str, sig = token.split(".", 1)
            expires = int(exp_str)
            if time.time() > expires:
                return False
            key = _safe_key(object_key)
            expected = hmac.new(_signing_secret(), f"{key}:{expires}".encode("utf-8"), hashlib.sha256).hexdigest()
            return hmac.compare_digest(expected, sig)
        except Exception:
            return False


storage_repo = StorageRepository()
