"""Read-only external connectors package (disabled by default via ENABLE_CONNECTORS=false)."""

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    MAX_CONNECTOR_BYTES,
    MAX_CONNECTOR_ROWS,
    PinnedHTTPSAdapter,
    connectors_enabled,
    decrypt_credential,
    encrypt_credential,
    get_max_connector_bytes,
    get_max_connector_rows,
    needs_credential_reencrypt,
    sanitize_connector_error,
    validate_https_url,
    validate_https_url_with_ips,
    validate_safe_host,
)

__all__ = [
    "CONNECTOR_TIMEOUT_SECONDS",
    "MAX_CONNECTOR_BYTES",
    "MAX_CONNECTOR_ROWS",
    "PinnedHTTPSAdapter",
    "connectors_enabled",
    "decrypt_credential",
    "encrypt_credential",
    "get_max_connector_bytes",
    "get_max_connector_rows",
    "needs_credential_reencrypt",
    "sanitize_connector_error",
    "validate_https_url",
    "validate_https_url_with_ips",
    "validate_safe_host",
]
