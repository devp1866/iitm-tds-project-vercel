"""
services/connectors/base.py — Autolysis v2 (Phase 5)
Shared SSRF denylist, timeout/row caps, and credential safety guards for
read-only external data connectors (gated by ENABLE_CONNECTORS=false).
"""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse

MAX_CONNECTOR_ROWS = 100_000
CONNECTOR_TIMEOUT_SECONDS = 10


def connectors_enabled() -> bool:
    return os.getenv("ENABLE_CONNECTORS", "false").strip().lower() == "true"


def require_connectors_enabled() -> None:
    if not connectors_enabled():
        raise PermissionError("External read-only connectors are disabled (ENABLE_CONNECTORS=false).")


def is_blocked_ip(ip_str: str) -> bool:
    """Return True for loopback, private RFC1918, link-local/metadata, multicast, or reserved IPs."""
    ip = ipaddress.ip_address(ip_str)
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return True
    # Explicitly guard cloud metadata IPv4/IPv6 addresses
    if str(ip) in {"169.254.169.254", "fd00:ec2::254"}:
        return True
    return False


def validate_safe_host(hostname: str, resolve_dns: bool = True) -> None:
    """Reject localhost, IP literals in private/metadata ranges, and DNS entries resolving there."""
    clean = (hostname or "").strip().lower().strip("[]")
    if not clean:
        raise ValueError("Hostname is required.")
    if clean in {"localhost", "localhost.localdomain", "metadata.google.internal"}:
        raise ValueError(f"Blocked internal hostname: {clean}.")

    # Direct IP literal check
    try:
        if is_blocked_ip(clean):
            raise ValueError(f"Blocked private or metadata IP address: {clean}.")
        return
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise

    if not resolve_dns:
        return

    try:
        infos = socket.getaddrinfo(clean, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname: {clean}.") from exc
    if not infos:
        raise ValueError(f"Hostname resolved to no addresses: {clean}.")
    for info in infos:
        addr = info[4][0]
        if is_blocked_ip(addr):
            raise ValueError(f"Hostname {clean} resolves to a blocked internal IP ({addr}).")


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


def encrypt_credential(secret_value: str) -> str:
    """Encrypt a connector credential using Fernet if `cryptography` is installed.

    Never falls back to custom/home-grown encryption (fail closed).
    """
    key = os.getenv("CONNECTOR_ENCRYPTION_KEY", "").strip()
    if not key:
        raise RuntimeError("CONNECTOR_ENCRYPTION_KEY is required to store connector credentials.")
    try:
        from cryptography.fernet import Fernet  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The 'cryptography' package is required to encrypt stored connector credentials."
        ) from exc
    return Fernet(key.encode("utf-8")).encrypt(secret_value.encode("utf-8")).decode("utf-8")


def decrypt_credential(token: str) -> str:
    """Decrypt a stored Fernet credential token."""
    key = os.getenv("CONNECTOR_ENCRYPTION_KEY", "").strip()
    if not key:
        raise RuntimeError("CONNECTOR_ENCRYPTION_KEY is required to decrypt connector credentials.")
    try:
        from cryptography.fernet import Fernet  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The 'cryptography' package is required to decrypt stored connector credentials."
        ) from exc
    return Fernet(key.encode("utf-8")).decrypt(token.encode("utf-8")).decode("utf-8")
