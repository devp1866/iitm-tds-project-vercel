"""
services/storage.py — Phase 3 Object Storage & Signed Download Abstraction

Abstracts large asset persistence outside PostgreSQL (Neon Object Storage / S3-compatible
when configured, with safe local bounded storage fallback in development).
Includes HMAC-SHA256 expiring signed tokens for revocable downloads.
"""

import hashlib
import hmac
import os
import re
import time
import structlog

logger = structlog.get_logger()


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
    clean = re.sub(r"[^A-Za-z0-9._/-]+", "_", object_key).lstrip("/.")
    clean = clean.replace("..", "_")
    return clean or "object.bin"


class StorageRepository:
    """Object storage interface supporting local fallback and S3/Neon Object Storage config."""

    def __init__(self):
        self.bucket = os.getenv("STORAGE_BUCKET", "").strip()
        self.endpoint = os.getenv("STORAGE_ENDPOINT_URL", "").strip()

    @property
    def backend_name(self) -> str:
        return "s3-compatible" if (self.bucket and self.endpoint) else "local-disk"

    def _require_local_backend(self) -> None:
        if self.backend_name == "s3-compatible":
            raise NotImplementedError(
                "S3-compatible object storage client is not yet configured; "
                "unset STORAGE_BUCKET/STORAGE_ENDPOINT_URL or wire an S3 SDK."
            )

    def put_object(self, object_key: str, data: bytes) -> dict:
        """Persist bytes externally by key and return storage metadata."""
        self._require_local_backend()
        key = _safe_key(object_key)
        dest = os.path.join(_local_root(), key.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as handle:
            handle.write(data)
        logger.info("storage_put", backend=self.backend_name, key=key, bytes=len(data))
        return {"key": key, "bytes": len(data), "backend": self.backend_name}

    def get_object(self, object_key: str) -> bytes | None:
        self._require_local_backend()
        key = _safe_key(object_key)
        dest = os.path.join(_local_root(), key.replace("/", os.sep))
        if not os.path.exists(dest):
            return None
        with open(dest, "rb") as handle:
            return handle.read()

    def delete_object(self, object_key: str) -> bool:
        self._require_local_backend()
        key = _safe_key(object_key)
        dest = os.path.join(_local_root(), key.replace("/", os.sep))
        if os.path.exists(dest):
            os.remove(dest)
            logger.info("storage_delete", key=key)
            return True
        return False

    def create_signed_token(self, object_key: str, ttl_seconds: int = 900) -> str:
        """Generate an expiring HMAC-SHA256 token authorizing read of `object_key`."""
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
