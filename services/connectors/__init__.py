"""Read-only external connectors package (Phase 5, disabled by default)."""

from services.connectors.base import (
    CONNECTOR_TIMEOUT_SECONDS,
    MAX_CONNECTOR_ROWS,
    connectors_enabled,
    validate_https_url,
    validate_safe_host,
)

__all__ = [
    "CONNECTOR_TIMEOUT_SECONDS",
    "MAX_CONNECTOR_ROWS",
    "connectors_enabled",
    "validate_https_url",
    "validate_safe_host",
]
