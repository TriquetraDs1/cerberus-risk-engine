"""Role-scoped API keys for the serving API.

Three roles, each a strict superset of the one before:

    service   POST /score, GET /metrics       a payments backend calling the engine
    analyst   + /explain, /audit/recent,      a human or the dashboard reviewing cases;
                /dispute, /copilot              the two LLM routes spend tokens
    admin     + /admin/*                      operational controls (the degradation demo)

`/health` is always open: a load balancer must be able to probe it without a secret.

Keys are read from the environment on every request, so they can be rotated without a
restart and tests can set them with `monkeypatch`:

    CERBERUS_SERVICE_KEYS   comma-separated, so two keys can overlap during a rotation
    CERBERUS_ANALYST_KEYS
    CERBERUS_ADMIN_KEYS

A key is accepted as `X-API-Key: <key>` or `Authorization: Bearer <key>` (the latter so a
Prometheus scrape config can authenticate).

**Open mode.** With no keys configured the API is open, exactly as before, so the local
demo and a fresh checkout work with no setup. That is a deliberate default and also the
dangerous one: a deployment that forgets to set keys is silently unauthenticated. Two
guards against that: `/health` reports `auth: "open"` and a warning is logged at startup,
and `CERBERUS_AUTH_REQUIRED=1` makes the service refuse to start without keys.

**What this does not do.** Keys identify a *caller*, not a *person*. There are no user
accounts, no per-user audit identity beyond a short key fingerprint in the logs, no
scopes finer than the three roles, and no key issuance or revocation service: rotating a
key means changing an environment variable. The rate limiter is in-process, so it is per
worker, and resets on restart. All of that is the right size for a service-to-service API
and the wrong size for a multi-tenant product.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Request

from cerberus.serving.logging_config import log_with_fields

logger = logging.getLogger("cerberus.auth")

ROLES = ("service", "analyst", "admin")  # ascending privilege
_ENV = {role: f"CERBERUS_{role.upper()}_KEYS" for role in ROLES}


@dataclass(frozen=True)
class Caller:
    """Who made the request, as far as the API can tell. Never holds the key itself."""

    role: str  # "open" when authentication is not configured
    fingerprint: str  # first 8 hex chars of sha256(key); "anonymous" in open mode


def _configured_keys() -> dict[str, list[str]]:
    return {
        role: [k.strip() for k in os.getenv(env, "").split(",") if k.strip()]
        for role, env in _ENV.items()
    }


def auth_mode() -> str:
    """"enforced" if any key is configured, else "open"."""
    return "enforced" if any(_configured_keys().values()) else "open"


def check_startup() -> None:
    """Called once at startup. Warn when open; refuse to start if auth was required."""
    if auth_mode() == "enforced":
        return
    if os.getenv("CERBERUS_AUTH_REQUIRED", "").lower() in ("1", "true", "yes"):
        raise RuntimeError(
            "CERBERUS_AUTH_REQUIRED is set but no API keys are configured. "
            "Set CERBERUS_SERVICE_KEYS / CERBERUS_ANALYST_KEYS / CERBERUS_ADMIN_KEYS."
        )
    logger.warning(
        "API authentication is OFF: no CERBERUS_*_KEYS are set, so every route, including the "
        "LLM and admin routes, is open. Set keys (and CERBERUS_AUTH_REQUIRED=1) for any deployment."
    )


def _presented_key(request: Request) -> str | None:
    key = request.headers.get("x-api-key")
    if key:
        return key.strip()
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return None


def _role_for(presented: str, keys: dict[str, list[str]]) -> str | None:
    """The role that `presented` matches, comparing in constant time against every
    configured key. Not short-circuiting on a match or on a length mismatch means the
    time taken does not reveal how much of a guess was right, or which role it hit.
    """
    probe = presented.encode()
    matched: str | None = None
    for role in ROLES:
        for candidate in keys[role]:
            if hmac.compare_digest(probe, candidate.encode()) and matched is None:
                matched = role
    return matched


def require_role(minimum: str) -> Callable[[Request], Caller]:
    """FastAPI dependency: 401 without a valid key, 403 with a valid key of too low a role."""
    if minimum not in ROLES:
        raise ValueError(f"unknown role {minimum!r}")

    def dependency(request: Request) -> Caller:
        keys = _configured_keys()
        if not any(keys.values()):
            return Caller(role="open", fingerprint="anonymous")

        presented = _presented_key(request)
        role = _role_for(presented, keys) if presented else None
        path = request.url.path
        if role is None:
            log_with_fields(
                logger, logging.WARNING, "auth rejected",
                reason="missing_key" if presented is None else "invalid_key",
                path=path, client=request.client.host if request.client else None,
            )
            raise HTTPException(
                status_code=401,
                detail="A valid API key is required (X-API-Key header or Authorization: Bearer).",
                headers={"WWW-Authenticate": "Bearer"},
            )
        fingerprint = hashlib.sha256(presented.encode()).hexdigest()[:8]
        if ROLES.index(role) < ROLES.index(minimum):
            log_with_fields(
                logger, logging.WARNING, "auth forbidden",
                role=role, required=minimum, path=path, key=fingerprint,
            )
            raise HTTPException(status_code=403, detail=f"This route needs the '{minimum}' role; your key is '{role}'.")
        return Caller(role=role, fingerprint=fingerprint)

    return dependency


# --------------------------------------------------------------------------------------
# Rate limiting, for the routes that spend LLM tokens
# --------------------------------------------------------------------------------------


class SlidingWindowLimiter:
    """Allow at most `limit` calls per `window` seconds per identity.

    In-process and per worker: with N workers the real ceiling is N times this. It exists
    to bound token spend from a leaked key or a runaway client, not to be a fair-share
    scheduler, and it is deliberately simple enough to read in one sitting.
    """

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, identity: str, limit: int, now: float | None = None) -> float | None:
        """Record a call. Returns None if allowed, else seconds until a slot frees up."""
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[identity]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= limit:
                return max(self.window - (now - hits[0]), 0.0)
            hits.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


llm_limiter = SlidingWindowLimiter()


def llm_rate_limit_per_minute() -> int:
    try:
        return max(int(os.getenv("CERBERUS_LLM_RATE_PER_MIN", "20")), 1)
    except ValueError:
        return 20


def rate_limit_llm(request: Request, caller: Caller) -> None:
    """Raise 429 if this caller has used up its LLM budget. In open mode every caller
    shares the single identity "anonymous", so the cap is a global ceiling on token spend."""
    retry_after = llm_limiter.check(caller.fingerprint, llm_rate_limit_per_minute())
    if retry_after is not None:
        log_with_fields(
            logger, logging.WARNING, "llm rate limit hit",
            key=caller.fingerprint, path=request.url.path, retry_after=round(retry_after, 1),
        )
        raise HTTPException(
            status_code=429,
            detail="Too many LLM requests; slow down.",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
