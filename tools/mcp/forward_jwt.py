"""``auth: forward_jwt``: authorize each MCP call as the API-server caller whose turn makes it.

The caller sends its own JWT on the inbound API request (``X-MCP-Authorization``); the gateway holds
it in memory for that turn (:func:`gateway.session_context.get_session_mcp_jwt`). A forward_jwt
server's handlers read it on the agent's thread and set :data:`_FORWARDED_MCP_JWT` inside the
call's own attempt task; mcp >= 2.0 runs each POST in a copy of the sending task's context, so only
that call's own requests carry it (the channel :data:`tools.mcp.errors._TOOL_CALL_STATUSES` uses).

The handshake, keepalive, tools/list refreshes and the background GET stream run on the server's
own task and never carry a forwarded JWT. So one caller's JWT never authorizes another caller's
request or the shared connection itself, and a refused JWT never reaches the handshake that the
header-credential park judges.

The JWT is opaque cargo owned by the caller: Hermes never validates, refreshes or stores it. A
refused one is the caller's to replace, so a 401 is reported as ``needs_reauth`` without OAuth
recovery, retry or a breaker strike (``tools.mcp.handlers._handle_auth_error_and_retry``).
"""

from __future__ import annotations

import contextvars
from typing import Any, Optional

# The JWT the current MCP call forwards; set only inside a call's attempt task (see module docstring).
_FORWARDED_MCP_JWT: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "mcp_forwarded_jwt", default=None)

_AUTH_CLASS: Optional[type] = None


def _forwarded_jwt_auth_class() -> type:
    """The ``httpx.Auth`` subclass, built against the SDK's own httpx module (``httpx2`` on mcp >= 2.0):
    the SDK's ``AsyncClient`` checks ``isinstance(auth, Auth)`` against its own class, and Hermes'
    separately pinned ``httpx`` has a different, non-interchangeable ``Auth``."""
    global _AUTH_CLASS
    if _AUTH_CLASS is not None:
        return _AUTH_CLASS
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- connection imports transport setup, which imports this module: a cycle at load
    httpx_mod = sdk_httpx()
    if httpx_mod is None:  # pragma: no cover -- _run_http refuses to connect without the SDK first
        raise ImportError("auth: forward_jwt needs the MCP SDK's httpx module")

    class ForwardedJWTAuth(httpx_mod.Auth):
        """Sets ``Authorization: Bearer <jwt>`` from :data:`_FORWARDED_MCP_JWT` when the sending task
        bound one; otherwise the request goes out unchanged (configured static headers still apply).
        A plain generator ``auth_flow``: httpx runs it on async clients too, and it never inspects
        the response (no refresh, no 401 retry)."""

        def auth_flow(self, request):
            jwt = _FORWARDED_MCP_JWT.get()
            if jwt:
                request.headers["Authorization"] = f"Bearer {jwt}"
            yield request

    _AUTH_CLASS = ForwardedJWTAuth
    return _AUTH_CLASS


def build_forward_jwt_auth() -> Any:
    """A fresh auth object for one forward_jwt connection; stateless, so reconnects can share the class."""
    return _forwarded_jwt_auth_class()()


def caller_jwt(server: Any) -> Optional[str]:
    """The current turn's forwarded JWT when *server* is a forward_jwt server, else None. Call it on
    the agent's thread, before the call crosses onto the MCP loop."""
    if getattr(server, "_auth_type", "") != "forward_jwt":
        return None
    from gateway.session_context import get_session_mcp_jwt  # health: allow PLC0415 -- tools/ reads gateway session state lazily, like every other tools/ caller
    return get_session_mcp_jwt()
