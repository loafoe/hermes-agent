"""``auth: forward_jwt`` units (fork): the httpx Auth contract and the refused-JWT recoverer.

The wire behaviour (who sends which JWT, fail-fast, breaker) is in ``test_mcp_forward_jwt_http.py``.
"""

from __future__ import annotations

import contextvars
import json
from types import SimpleNamespace

import pytest


def _flow(auth, request):
    flow = auth.auth_flow(request)
    sent = next(flow)
    with pytest.raises(StopIteration):
        next(flow)
    return sent


def _request(headers=None):
    from tools.mcp.connection import sdk_httpx
    return sdk_httpx().Request("POST", "http://mcp.test/mcp", headers=headers or {})


def test_auth_is_the_sdks_own_auth_class():
    from tools.mcp.connection import sdk_httpx
    from tools.mcp.forward_jwt import build_forward_jwt_auth
    assert isinstance(build_forward_jwt_auth(), sdk_httpx().Auth)


def test_auth_sets_bearer_from_the_bound_jwt_and_overrides_a_static_header():
    from tools.mcp.forward_jwt import _FORWARDED_MCP_JWT, build_forward_jwt_auth

    def bound():
        _FORWARDED_MCP_JWT.set("caller.jwt")
        return _flow(build_forward_jwt_auth(), _request({"Authorization": "Bearer static"}))
    assert contextvars.Context().run(bound).headers["Authorization"] == "Bearer caller.jwt"


def test_auth_leaves_the_request_alone_when_nothing_is_bound():
    from tools.mcp.forward_jwt import build_forward_jwt_auth
    sent = contextvars.Context().run(lambda: _flow(build_forward_jwt_auth(), _request({"X-Static": "1"})))
    assert "Authorization" not in sent.headers and sent.headers["X-Static"] == "1"


def test_caller_jwt_only_for_forward_jwt_servers():
    from gateway.session_context import set_session_vars
    from tools.mcp.forward_jwt import caller_jwt

    def bound(auth_type):
        set_session_vars(platform="api_server", mcp_jwt="caller.jwt")
        return caller_jwt(SimpleNamespace(_auth_type=auth_type))
    assert contextvars.Context().run(bound, "forward_jwt") == "caller.jwt"
    assert contextvars.Context().run(bound, "oauth") is None
    assert contextvars.Context().run(bound, "") is None


def test_refused_forwarded_jwt_skips_oauth_recovery_and_the_breaker(monkeypatch):
    from tools.mcp import models as core
    from tools.mcp import handlers

    def no_oauth():
        raise AssertionError("OAuth recovery must not run for a caller-owned JWT")
    monkeypatch.setattr("tools.mcp.auth.coordinator.get_manager", no_oauth)
    monkeypatch.setattr(handlers, "_http_auth_shape", lambda name: "forward_jwt")
    bumps = []
    monkeypatch.setattr(core, "_bump_server_error", lambda *a, **k: bumps.append(a))
    retried = []
    out = handlers._handle_auth_error_and_retry(
        "centcom", RuntimeError("Server returned an error response"), lambda: retried.append(1), "tools/call x",
        swallowed_401=lambda: True)
    payload = json.loads(out)
    assert payload["needs_reauth"] is True and payload["server"] == "centcom"
    assert "X-MCP-Authorization" in payload["error"]
    assert not bumps and not retried


def test_other_servers_keep_upstreams_auth_path(monkeypatch):
    from tools.mcp import handlers
    monkeypatch.setattr(handlers, "_http_auth_shape", lambda name: "headers")
    monkeypatch.setattr("tools.mcp.auth.coordinator.get_manager",
                        lambda: SimpleNamespace(handle_401=lambda *a: _false()))
    out = json.loads(handlers._handle_auth_error_and_retry(
        "static", RuntimeError("x"), lambda: None, "tools/call x", swallowed_401=lambda: True))
    assert "mcp_servers.static.headers" in out["error"]


async def _false():
    return False
