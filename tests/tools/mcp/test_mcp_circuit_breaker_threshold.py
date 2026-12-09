"""Fork: ``_CIRCUIT_BREAKER_THRESHOLD`` is raised from upstream's 3 to 30.

Upstream's own ``tests/tools/mcp/test_mcp_circuit_breaker.py`` (half-open/cooldown/reconnect
machinery against ``tools/mcp/client.py``) was removed when that module was split into
``tools/mcp/{models,policy,handlers,connection,manager}.py`` — that structural behavior is
covered by upstream's own tests against the new layout (e.g. ``test_mcp_stdio_lifecycle.py``,
``test_mcp_parked_tool_revival.py``). This file only locks in the fork's one-constant change,
directly against the new ``tools.mcp.policy``/``tools.mcp.models`` seam, so a future port that
silently resets the threshold back to 3 fails loudly.
"""
import json

from tools.mcp.models import (
    _CIRCUIT_BREAKER_THRESHOLD,
    _resolve_server_key,
    get_runtime_store,
)
from tools.mcp.policy import _check_circuit_breaker


def _cleanup(store, key):
    store.error_counts.pop(key, None)
    store.breaker_opened_at.pop(key, None)
    store.errors_all_application.pop(key, None)


def test_circuit_breaker_threshold_is_30_not_3():
    assert _CIRCUIT_BREAKER_THRESHOLD == 30


def test_breaker_stays_closed_below_threshold(monkeypatch):
    store = get_runtime_store()
    key = _resolve_server_key("srv-below-threshold")
    _cleanup(store, key)
    try:
        store.error_counts[key] = _CIRCUIT_BREAKER_THRESHOLD - 1
        store.breaker_opened_at[key] = 0.0
        monkeypatch.setattr("tools.mcp.policy.time.monotonic", lambda: 1000.0)
        assert _check_circuit_breaker("srv-below-threshold") is None, (
            "a server below the raised threshold must not be short-circuited"
        )
    finally:
        _cleanup(store, key)


def test_breaker_opens_at_threshold(monkeypatch):
    store = get_runtime_store()
    key = _resolve_server_key("srv-at-threshold")
    _cleanup(store, key)
    try:
        store.error_counts[key] = _CIRCUIT_BREAKER_THRESHOLD
        store.breaker_opened_at[key] = 1000.0
        monkeypatch.setattr("tools.mcp.policy.time.monotonic", lambda: 1000.0)
        result = _check_circuit_breaker("srv-at-threshold")
        assert result is not None, "a server at the raised threshold must be short-circuited"
        parsed = json.loads(result)
        assert "unreachable" in parsed["error"].lower()
    finally:
        _cleanup(store, key)
