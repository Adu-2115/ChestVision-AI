"""
HMAC-signed possession token for the server-side report download route.

This is deliberately NOT real authentication/ownership — there is no
Supabase JWT verification anywhere in this backend yet. A token here
proves only "you received this scan's predict() response", not "you are
an authenticated account holder who owns this scan." It exists to close
the "no scan access by guessable sequential id" gap cheaply, without
building a full auth system as part of this change. Full JWT + per-user
ownership is deferred to a future auth/History slice.

In production (ENVIRONMENT=production), REPORT_TOKEN_SECRET must be set
explicitly — there is no random fallback. A fallback regenerated on
every restart would make tokens silently stop working after every
redeploy, and an unset secret in production is itself worth failing
loudly on rather than papering over with a secret nobody configured.
Outside production (local dev, tests), a random per-process secret is
used automatically so the feature works without any extra setup.
"""
import hmac
import hashlib
import os
import secrets
import logging

logger = logging.getLogger("chestvision.report_token")

_cached_dev_secret = None


def _get_secret():
    """
    Resolved fresh on every call (one or two cheap os.getenv lookups)
    rather than cached at import time, so behavior is correct regardless
    of when REPORT_TOKEN_SECRET/ENVIRONMENT are set relative to import,
    and so this is straightforwardly testable without reloading the
    module. The random dev/test fallback secret IS cached in a
    module-level variable, since it must stay stable across calls within
    a process — a token generated a moment ago must still verify.
    """
    global _cached_dev_secret

    env_secret = os.getenv('REPORT_TOKEN_SECRET')
    if env_secret:
        return env_secret

    environment = os.getenv('ENVIRONMENT', 'development')
    if environment == 'production':
        return None

    if _cached_dev_secret is None:
        _cached_dev_secret = secrets.token_hex(32)
    return _cached_dev_secret


def is_configured() -> bool:
    """True if a report token can currently be issued/verified."""
    return _get_secret() is not None


def generate_token(scan_id: int) -> str:
    secret = _get_secret()
    if secret is None:
        logger.error(
            "REPORT_TOKEN_SECRET is not set in production — refusing to "
            "issue a report token. Set it as a real deployment secret."
        )
        raise RuntimeError("Report tokens are not configured in production.")
    return hmac.new(secret.encode(), str(scan_id).encode(), hashlib.sha256).hexdigest()


def verify_token(scan_id: int, token: str) -> bool:
    if not token:
        return False
    secret = _get_secret()
    if secret is None:
        return False
    expected = hmac.new(secret.encode(), str(scan_id).encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, token)
