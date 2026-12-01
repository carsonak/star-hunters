"""Anonymous, server-issued, HMAC-signed session tokens for finer-grained rate limiting.

A token is ``v1.<random id>.<issued-at epoch>.<signature>``. It carries no personal data,
is never stored server-side, and is not a cookie. It only lets the cold-miss limiter give
each browsing session its own bucket so clients sharing one NAT address do not starve each
other. It is a good-citizen guard, not a defense against a determined attacker, who can
simply discard tokens and fall back to the strict per-IP bucket.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time

SESSION_HEADER = "X-SH-Session"
SESSION_TOKEN_TTL_SECONDS = 24 * 3600
_VERSION = "v1"
_SIG_HEX_CHARS = 32


class SessionTokenSigner:
    """Mint and verify anonymous session tokens with a process or Fly-secret HMAC key."""

    def __init__(self, secret: bytes | None = None, ttl_seconds: int = SESSION_TOKEN_TTL_SECONDS):
        """Initialise with ``secret``, ``SESSION_HMAC_SECRET``, or a random per-process key."""
        if secret is None:
            env_secret = os.environ.get("SESSION_HMAC_SECRET", "").strip()
            secret = env_secret.encode() if env_secret else secrets.token_bytes(32)
        self._secret = secret
        self._ttl = max(1, int(ttl_seconds))

    def _sign(self, session_id: str, issued_at: int) -> str:
        msg = f"{_VERSION}.{session_id}.{issued_at}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()[:_SIG_HEX_CHARS]

    def mint(self, now: float | None = None) -> str:
        """Return a fresh signed token with a new random session ID."""
        issued_at = int(time.time() if now is None else now)
        session_id = secrets.token_hex(8)
        return f"{_VERSION}.{session_id}.{issued_at}.{self._sign(session_id, issued_at)}"

    def verify(self, token: str | None, now: float | None = None) -> str | None:
        """Return the session ID for a valid, unexpired token, else ``None``."""
        if not token or len(token) > 128:
            return None
        parts = token.strip().split(".")
        if len(parts) != 4 or parts[0] != _VERSION:
            return None
        _, session_id, issued_raw, signature = parts
        try:
            issued_at = int(issued_raw)
        except ValueError:
            return None
        current = time.time() if now is None else now
        if issued_at > current + 60 or current - issued_at > self._ttl:
            return None
        if not hmac.compare_digest(signature, self._sign(session_id, issued_at)):
            return None
        return session_id
