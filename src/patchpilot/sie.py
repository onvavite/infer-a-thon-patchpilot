"""SIE availability probe.

Checked once per process; result cached. Probes ``GET {SIE_URL}/health``
with a short timeout so the fallback path never stalls.
"""

from __future__ import annotations

import logging
import threading

import httpx

from .config import SIE_FALLBACK_NOTICE, Settings

log = logging.getLogger("patchpilot.sie")

_lock = threading.Lock()
_state: dict[str, bool] = {}


def sie_available(settings: Settings) -> bool:
    """Return True if the SIE server answers its health endpoint."""
    key = settings.sie_url
    with _lock:
        if key in _state:
            return _state[key]
    try:
        # trust_env=False: SIE is a local/LAN service; ambient HTTP_PROXY
        # vars must not reroute (or break) the health probe.
        resp = httpx.get(
            f"{settings.sie_url.rstrip('/')}/health",
            timeout=settings.sie_timeout_s,
            trust_env=False,
        )
        ok = resp.status_code < 500
    except (httpx.HTTPError, ValueError):
        ok = False
    with _lock:
        _state[key] = ok
    if not ok:
        log.warning("%s (SIE_URL=%s)", SIE_FALLBACK_NOTICE, settings.sie_url)
    return ok


def reset_sie_cache() -> None:
    """Clear the cached availability result (tests)."""
    with _lock:
        _state.clear()
