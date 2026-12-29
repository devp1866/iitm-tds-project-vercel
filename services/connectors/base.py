"""
services/connectors/base.py — Autolysis Read-Only Connectors Foundation
Shared SSRF denylist, DNS-rebinding-safe PinnedHTTPSAdapter, dynamic row/byte caps,
error sanitizer, and pluggable envelope encryption seam:
  - fernet (default): MultiFernet rotation via CONNECTOR_ENCRYPTION_KEYS (fallback CONNECTOR_ENCRYPTION_KEY)
  - oci_vault: OCI Vault KMS envelope encryption (AES-256-GCM per-record DEK wrapped by KMS)

Ciphertexts are version-prefixed (`fernet:v1:...` / `oci:v1:...`) for zero-downtime
migration from Render free tier to OCI Vault without rewriting routes, DB, or UI.
Legacy unprefixed Fernet tokens continue to decrypt cleanly and flag `needs_credential_reencrypt()`.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import os
import re
import socket
import threading
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPSConnection
from urllib3.connectionpool import HTTPSConnectionPool
from urllib3.util.connection import create_connection

MAX_CONNECTOR_ROWS = 25_000
MAX_CONNECTOR_BYTES = 10 * 1024 * 1024
CONNECTOR_TIMEOUT_SECONDS = 10

_FERNET_PREFIX = "fernet:v1:"
_OCI_PREFIX = "oci:v1:"
_OCI_CLIENT_LOCK = threading.Lock()
_OCI_CLIENTS: dict[tuple[str, str], object] = {}

_DSN_RE = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)
_STRIPE_KEY_RE = re.compile(r"\b(?:rk|sk|pk)_(?:test|live)_[A-Za-z0-9]+\b")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_CRED_KV_RE = re.compile(r"((?:password|passwd|pwd|token|secret|api[_-]?key)=)[^&\s'\";,]+", re.IGNORECASE)
_URL_QUERY_RE = re.compile(r"(https://[^\s?]+)\?\S+", re.IGNORECASE)
_CTRL_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")


def get_max_connector_rows() -> int:
    try:
        raw = int(os.getenv("CONNECTOR_MAX_ROWS", str(MAX_CONNECTOR_ROWS)))
    except (TypeError, ValueError):
        raw = MAX_CONNECTOR_ROWS
    return max(1, min(raw, 100_000))


def get_max_connector_bytes() -> int:
    try:
        raw = int(os.getenv("CONNECTOR_MAX_BYTES", str(MAX_CONNECTOR_BYTES)))
    except (TypeError, ValueError):
        raw = MAX_CONNECTOR_BYTES
    return max(1024, min(raw, 100 * 1024 * 1024))


def connectors_enabled() -> bool:
    return os.getenv("ENABLE_CONNECTORS", "false").strip().lower() == "true"


def require_connectors_enabled() -> None:
    if not connectors_enabled():
        raise PermissionError("External read-only connectors are disabled (ENABLE_CONNECTORS=false).")


def is_blocked_ip(ip_str: str) -> bool:
    """Return True for non-global, loopback, private, link-local/metadata, multicast, or reserved IPs."""
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    # Explicitly guard cloud metadata IPv4/IPv6 addresses (including Alibaba 100.100.100.200)
    if str(ip) in {"169.254.169.254", "100.100.100.200", "fd00:ec2::254"}:
        return True
    return False


def _is_non_canonical_ipv4_literal(host: str) -> bool:
    """Detect decimal, hex, octal, or shortened IPv4 literals (e.g. 2130706433, 0x7f000001, 127.1)."""
    parts = host.split(".")
    if not parts or len(parts) > 4:
        return False
    if not all(p.isdigit() or p.startswith("0x") for p in parts):
        return False
    if len(parts) < 4:
        return True
    return any(p.startswith("0x") or (len(p) > 1 and p.startswith("0")) for p in parts)


def validate_safe_host(hostname: str, resolve_dns: bool = True) -> list[str]:
    """Reject internal/metadata hosts and return validated public IP strings when DNS is resolved."""
    clean = (hostname or "").strip().lower().strip("[]")
    if not clean:
        raise ValueError("Hostname is required.")
    if clean in {"localhost", "localhost.localdomain", "metadata.google.internal"}:
        raise ValueError(f"Blocked internal hostname: {clean}.")
    if _is_non_canonical_ipv4_literal(clean):
        raise ValueError(f"Blocked non-canonical IPv4 literal: {clean}.")

    # Direct IP literal check
    try:
        if is_blocked_ip(clean):
            raise ValueError(f"Blocked private or metadata IP address: {clean}.")
        return [str(ipaddress.ip_address(clean))]
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise

    if not resolve_dns:
        return []

    try:
        infos = socket.getaddrinfo(clean, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname: {clean}.") from exc
    if not infos:
        raise ValueError(f"Hostname resolved to no addresses: {clean}.")
    resolved: list[str] = []
    for info in infos:
        addr = info[4][0]
        if is_blocked_ip(addr):
            raise ValueError(f"Hostname {clean} resolves to a blocked internal IP ({addr}).")
        if addr not in resolved:
            resolved.append(addr)
    return resolved


def validate_https_url(url: str, allowed_hosts: set[str] | None = None, resolve_dns: bool = True) -> str:
    """Require strict HTTPS scheme, safe host, optional allowlist, and no embedded credentials."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() != "https":
        raise ValueError("Connector URL must use HTTPS.")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in URLs are not allowed.")
    host = (parsed.hostname or "").lower()
    if allowed_hosts and host not in allowed_hosts:
        raise ValueError(f"Host '{host}' is not allowed for this connector.")
    validate_safe_host(host, resolve_dns=resolve_dns)
    return parsed.geturl()


def validate_https_url_with_ips(
    url: str,
    allowed_hosts: set[str] | None = None,
    resolve_dns: bool = True,
) -> tuple[str, str, list[str]]:
    """Validate strict HTTPS URL and return `(normalized_url, hostname, pinned_ips)`."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() != "https":
        raise ValueError("Connector URL must use HTTPS.")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in URLs are not allowed.")
    host = (parsed.hostname or "").lower()
    if allowed_hosts and host not in allowed_hosts:
        raise ValueError(f"Host '{host}' is not allowed for this connector.")
    ips = validate_safe_host(host, resolve_dns=resolve_dns)
    return parsed.geturl(), host, ips


class _PinnedHTTPSConnection(HTTPSConnection):
    """Connect TCP directly to a validated pinned IP while preserving TLS SNI and cert host."""

    pinned_ip: str | None = None

    def _new_conn(self) -> socket.socket:
        target_host = self.pinned_ip or self.host
        sock = create_connection(
            (target_host, self.port),
            self.timeout,
            source_address=self.source_address,
            socket_options=self.socket_options,
        )
        return sock


class _PinnedHTTPSConnectionPool(HTTPSConnectionPool):
    ConnectionCls = _PinnedHTTPSConnection

    def __init__(self, *args, pinned_ip: str | None = None, **kwargs):
        self._pinned_ip = pinned_ip
        super().__init__(*args, **kwargs)

    def _new_conn(self):
        conn = super()._new_conn()
        if isinstance(conn, _PinnedHTTPSConnection):
            conn.pinned_ip = self._pinned_ip
            conn.assert_hostname = self.host
        return conn


class PinnedHTTPSAdapter(HTTPAdapter):
    """requests HTTPAdapter that pins TCP egress to a pre-validated IP (prevents DNS rebinding)."""

    def __init__(self, hostname: str, pinned_ip: str, **kwargs):
        self.pinned_hostname = (hostname or "").lower()
        self.pinned_ip = pinned_ip
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)
        # Ensure urllib3's PoolManager constructs pinned pools for HTTPS.
        pinned_ip = self.pinned_ip
        pinned_host = self.pinned_hostname

        def _pool_factory(host, port, **kw):
            use_ip = pinned_ip if (host or "").lower() == pinned_host else None
            return _PinnedHTTPSConnectionPool(host, port, pinned_ip=use_ip, **kw)

        self.poolmanager.pool_classes_by_scheme = {
            **self.poolmanager.pool_classes_by_scheme,
            "https": _pool_factory,
        }


def make_pinned_https_session(hostname: str, pinned_ips: list[str]) -> requests.Session:
    """Create a requests.Session with TLS-SNI-preserving IP pinning and no env proxies."""
    session = requests.Session()
    session.trust_env = False
    if pinned_ips:
        session.mount("https://", PinnedHTTPSAdapter(hostname, pinned_ips[0]))
    return session


def sanitize_connector_error(err: object, secrets: list[str] | None = None, max_len: int = 240) -> str:
    """Scrub DSNs, keys, bearer tokens, query strings, and control chars; cap <= 240 chars."""
    text = str(err or "Connector request failed.")
    for secret in secrets or ():
        if secret and len(secret) >= 4:
            text = text.replace(secret, "[REDACTED]")
    text = _DSN_RE.sub("postgresql://[REDACTED]", text)
    text = _STRIPE_KEY_RE.sub("[REDACTED_KEY]", text)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    text = _CRED_KV_RE.sub(r"\1[REDACTED]", text)
    text = _URL_QUERY_RE.sub(r"\1?[REDACTED]", text)
    text = _CTRL_RE.sub(" ", text).strip()
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text or "Connector request failed."


# ─────────────────────────────────────────────────────────────────────────────
# PLUGGABLE ENVELOPE ENCRYPTION SEAM (`fernet` MultiFernet | `oci_vault` KMS)
# ─────────────────────────────────────────────────────────────────────────────

def _active_kms_provider() -> str:
    raw = os.getenv("CONNECTOR_KMS_PROVIDER", "fernet").strip().lower()
    if raw not in {"fernet", "oci_vault"}:
        raise RuntimeError(f"Unsupported CONNECTOR_KMS_PROVIDER: {raw!r}. Use 'fernet' or 'oci_vault'.")
    return raw


def _load_fernet_keys() -> list[str]:
    multi = os.getenv("CONNECTOR_ENCRYPTION_KEYS", "").strip()
    if multi:
        keys = [k.strip() for k in multi.split(",") if k.strip()]
        if keys:
            return keys
    single = os.getenv("CONNECTOR_ENCRYPTION_KEY", "").strip()
    if single:
        return [single]
    raise RuntimeError(
        "CONNECTOR_ENCRYPTION_KEYS (or CONNECTOR_ENCRYPTION_KEY) is required to encrypt/decrypt connector credentials."
    )


def _get_multifernet():
    try:
        from cryptography.fernet import Fernet, MultiFernet
    except ImportError as exc:
        raise RuntimeError(
            "The 'cryptography' package is required to encrypt stored connector credentials."
        ) from exc
    keys = _load_fernet_keys()
    try:
        fernets = [Fernet(k.encode("utf-8")) for k in keys]
    except Exception as exc:
        raise RuntimeError("Invalid Fernet key in CONNECTOR_ENCRYPTION_KEYS / CONNECTOR_ENCRYPTION_KEY.") from exc
    return MultiFernet(fernets), fernets


def _normalize_aad(aad: dict[str, str] | None) -> tuple[dict[str, str] | None, bytes | None]:
    if not aad:
        return None, None
    clean = {str(k): str(v) for k, v in sorted(aad.items()) if k and v is not None}
    if not clean:
        return None, None
    return clean, json.dumps(clean, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _get_oci_crypto_client(crypto_endpoint: str):
    auth_mode = os.getenv("OCI_AUTH_MODE", "instance_principal").strip().lower()
    cache_key = (crypto_endpoint, auth_mode)
    with _OCI_CLIENT_LOCK:
        cached = _OCI_CLIENTS.get(cache_key)
        if cached is not None:
            return cached
        try:
            import oci  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "The 'oci' Python SDK is required when CONNECTOR_KMS_PROVIDER=oci_vault."
            ) from exc
        if auth_mode == "instance_principal":
            signer = oci.auth.signers.InstancePrincipalsSecurityTokenSigner()
            client = oci.key_management.KmsCryptoClient(
                config={},
                service_endpoint=crypto_endpoint,
                signer=signer,
            )
        elif auth_mode == "config_file":
            config = oci.config.from_file()
            client = oci.key_management.KmsCryptoClient(
                config=config,
                service_endpoint=crypto_endpoint,
            )
        else:
            raise RuntimeError(f"Unsupported OCI_AUTH_MODE: {auth_mode!r}. Use 'instance_principal' or 'config_file'.")
        _OCI_CLIENTS[cache_key] = client
        return client


def _oci_encrypt(secret_value: str, aad: dict[str, str] | None = None) -> str:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    endpoint = os.getenv("OCI_KMS_CRYPTO_ENDPOINT", "").strip()
    key_id = os.getenv("OCI_KMS_KEY_ID", "").strip()
    if not endpoint or not key_id:
        raise RuntimeError("OCI_KMS_CRYPTO_ENDPOINT and OCI_KMS_KEY_ID are required for oci_vault provider.")
    aad_dict, aad_bytes = _normalize_aad(aad)
    client = _get_oci_crypto_client(endpoint)
    try:
        import oci  # type: ignore[import-not-found]
        gen_details = oci.key_management.models.GenerateKeyDetails(
            key_id=key_id,
            key_shape=oci.key_management.models.KeyShape(algorithm="AES", length=32),
            include_plaintext_key=True,
            associated_data=aad_dict,
        )
    except ImportError:
        # Allows unit tests to inject a fake client via monkeypatching `_get_oci_crypto_client` without installing `oci`.
        gen_details = {
            "key_id": key_id,
            "key_shape": {"algorithm": "AES", "length": 32},
            "include_plaintext_key": True,
            "associated_data": aad_dict,
        }
    gen_resp = client.generate_data_encryption_key(gen_details)
    dek_bytes = base64.b64decode(gen_resp.data.plaintext)
    edek_b64 = gen_resp.data.ciphertext
    nonce = os.urandom(12)
    ct = AESGCM(dek_bytes).encrypt(nonce, secret_value.encode("utf-8"), aad_bytes)
    envelope = {
        "key_id": key_id,
        "edek": edek_b64,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ct": base64.b64encode(ct).decode("ascii"),
    }
    packed = base64.urlsafe_b64encode(json.dumps(envelope, separators=(",", ":")).encode("utf-8")).decode("ascii")
    return f"{_OCI_PREFIX}{packed}"


def _oci_decrypt(packed_b64: str, aad: dict[str, str] | None = None) -> str:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    endpoint = os.getenv("OCI_KMS_CRYPTO_ENDPOINT", "").strip()
    if not endpoint:
        raise RuntimeError("OCI_KMS_CRYPTO_ENDPOINT is required to decrypt oci_vault credentials.")
    envelope = json.loads(base64.urlsafe_b64decode(packed_b64.encode("ascii")).decode("utf-8"))
    aad_dict, aad_bytes = _normalize_aad(aad)
    client = _get_oci_crypto_client(endpoint)
    try:
        import oci  # type: ignore[import-not-found]
        dec_details = oci.key_management.models.DecryptDataDetails(
            key_id=envelope["key_id"],
            ciphertext=envelope["edek"],
            encryption_algorithm="AES_256_GCM",
            associated_data=aad_dict,
        )
    except ImportError:
        dec_details = {
            "key_id": envelope["key_id"],
            "ciphertext": envelope["edek"],
            "encryption_algorithm": "AES_256_GCM",
            "associated_data": aad_dict,
        }
    dec_resp = client.decrypt(dec_details)
    dek_bytes = base64.b64decode(dec_resp.data.plaintext)
    nonce = base64.b64decode(envelope["nonce"])
    ct = base64.b64decode(envelope["ct"])
    return AESGCM(dek_bytes).decrypt(nonce, ct, aad_bytes).decode("utf-8")


def encrypt_credential(secret_value: str, *, aad: dict[str, str] | None = None) -> str:
    """Encrypt a connector credential using the active KMS provider (fail-closed)."""
    provider = _active_kms_provider()
    if provider == "oci_vault":
        return _oci_encrypt(secret_value, aad=aad)
    mf, _ = _get_multifernet()
    token = mf.encrypt(secret_value.encode("utf-8")).decode("utf-8")
    return f"{_FERNET_PREFIX}{token}"


def decrypt_credential(token: str, *, aad: dict[str, str] | None = None) -> str:
    """Decrypt a versioned (`fernet:v1:` / `oci:v1:`) or legacy unprefixed Fernet credential."""
    if not token or not isinstance(token, str):
        raise RuntimeError("Stored connector credential is missing or invalid.")
    if token.startswith(_OCI_PREFIX):
        return _oci_decrypt(token[len(_OCI_PREFIX):], aad=aad)
    raw = token[len(_FERNET_PREFIX):] if token.startswith(_FERNET_PREFIX) else token
    mf, _ = _get_multifernet()
    return mf.decrypt(raw.encode("utf-8")).decode("utf-8")


def needs_credential_reencrypt(token: str) -> bool:
    """Return True when ciphertext uses an older provider, lacks a prefix, or uses a rotated Fernet key."""
    if not token:
        return False
    provider = _active_kms_provider()
    if provider == "oci_vault":
        if not token.startswith(_OCI_PREFIX):
            return True
        active_key = os.getenv("OCI_KMS_KEY_ID", "").strip()
        if active_key:
            try:
                env = json.loads(base64.urlsafe_b64decode(token[len(_OCI_PREFIX):].encode("ascii")).decode("utf-8"))
                return env.get("key_id") != active_key
            except Exception:
                return True
        return False
    if not token.startswith(_FERNET_PREFIX):
        return True
    try:
        _, fernets = _get_multifernet()
        if len(fernets) <= 1:
            return False
        raw = token[len(_FERNET_PREFIX):].encode("utf-8")
        fernets[0].decrypt(raw)
        return False
    except Exception:
        return True
