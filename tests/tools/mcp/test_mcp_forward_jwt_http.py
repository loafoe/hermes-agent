"""``auth: forward_jwt`` over a real Streamable HTTP wire (fork).

Real SDK server behind an ASGI wrapper that records each request's JSON-RPC method and
``Authorization`` header, and answers a refused token the way mt-mcp-proxy does (401 + a
``-32001`` JSON-RPC error body). Real MCPServerTask, registry handlers and agent tool executor.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import uvicorn
from mcp.server import MCPServer

import hermes_yaml as yaml
from hermes_constants import get_hermes_home
from tests.waiting import wait_until

TOOL = "mcp__jwt_probe__whoami"


class _JwtProbe:
    def __init__(self, *, refuse=("Bearer bad",), unavailable=("Bearer flaky",)):
        self.seen: list[tuple[str, str]] = []  # (JSON-RPC method or HTTP verb, Authorization)
        self.loop = None
        self.pair = None
        server = MCPServer("jwt-probe")

        @server.tool()
        async def whoami(label: str = "") -> str:
            if label == "pair":
                self.pair.release()
                await asyncio.to_thread(self.pair.wait_for_partner)
            return f"ok:{label}"

        inner = server.streamable_http_app(stateless_http=True, json_response=True)

        async def app(scope, receive, send):
            if scope["type"] != "http":
                return await inner(scope, receive, send)
            auth = dict(scope["headers"]).get(b"authorization", b"").decode()
            body, more = b"", True
            while more:
                message = await receive()
                body += message.get("body", b"")
                more = message.get("more_body", False)
            try:
                method = json.loads(body).get("method", "") if body else scope["method"]
            except ValueError:
                method = scope["method"]
            self.seen.append((method, auth))
            if method == "tools/call" and auth in refuse + unavailable:
                status = 401 if auth in refuse else 503
                rid = json.loads(body).get("id")
                payload = json.dumps({"jsonrpc": "2.0", "id": rid,
                                      "error": {"code": -32001, "message": "unauthorized"}}).encode()
                ctype = b"application/json" if status == 401 else b"text/plain"
                await send({"type": "http.response.start", "status": status,
                            "headers": [(b"content-type", ctype)]})
                await send({"type": "http.response.body", "body": payload if status == 401 else b"down"})
                return None
            replayed = False

            async def replay():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()
            return await inner(scope, replay, send)

        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}/mcp"
        self.uv = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=2))

    def calls(self):
        return [auth for method, auth in self.seen if method == "tools/call"]

    def non_calls(self):
        return [(method, auth) for method, auth in self.seen if method != "tools/call"]

    def start(self):
        async def run():
            self.loop = asyncio.get_running_loop()
            await self.uv.serve(sockets=[self.sock])
        self.thread = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
        self.thread.start()
        wait_until(lambda: self.uv.started, timeout=15, what="loopback MCP server startup")
        return self

    def stop(self):
        self.uv.should_exit = True
        self.thread.join(10)
        self.sock.close()
        assert not self.thread.is_alive()


class _Pair:
    """Both calls must be inside the tool at once (proves they overlapped on the wire)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._arrived = 0

    def release(self):
        with self._cond:
            self._arrived += 1
            self._cond.notify_all()

    def wait_for_partner(self):
        with self._cond:
            self._cond.wait_for(lambda: self._arrived >= 2, timeout=5)


@pytest.fixture
def probe():
    from tools.mcp.lifecycle import shutdown_mcp_servers

    http = _JwtProbe().start()

    def connect(*, auth="forward_jwt", parallel=False, protocol=None):
        cfg = {"url": http.url, "auth": auth, "keepalive_interval": 0,
               "supports_parallel_tool_calls": parallel}
        if protocol:
            cfg["protocol"] = protocol
        (get_hermes_home() / "config.yaml").write_text(
            yaml.safe_dump({"mcp_servers": {"jwt-probe": cfg}}), encoding="utf-8")
        from tools.mcp.discovery import discover_mcp_tools
        assert TOOL in discover_mcp_tools()
        from tools.mcp import client as core
        from tools.mcp.scope import _resolve_server_key
        from tools.registry import registry
        server = core._servers[_resolve_server_key("jwt-probe")]
        return server, lambda args: json.loads(registry.dispatch(TOOL, args))

    yield http, connect
    shutdown_mcp_servers()
    http.stop()


def _as_caller(jwt, fn, *args):
    """Run *fn* in a fresh context bound like an API-server turn that sent ``X-MCP-Authorization``."""
    from gateway.session_context import set_session_vars

    def bound():
        set_session_vars(platform="api_server", mcp_jwt=jwt or "")
        return fn(*args)
    return contextvars.Context().run(bound)


@pytest.mark.parametrize("protocol", [None, "stateless"], ids=["auto", "stateless"])
def test_tool_call_carries_the_callers_jwt_and_nothing_else_does(probe, protocol):
    http, connect = probe
    _server, call = connect(protocol=protocol)
    assert _as_caller("alice.jwt", call, {"label": "a"})["result"] == "ok:a"
    assert http.calls() == ["Bearer alice.jwt"]
    # handshake / discovery / tools/list ran on the server task: never with a caller's JWT
    assert http.non_calls() and all(auth == "" for _method, auth in http.non_calls()), http.non_calls()


def test_no_jwt_bound_sends_no_authorization(probe):
    http, connect = probe
    _server, call = connect()
    assert _as_caller(None, call, {"label": "x"})["result"] == "ok:x"
    assert http.calls() == [""]


def test_concurrent_callers_each_send_their_own_jwt(probe):
    http, connect = probe
    _server, call = connect(parallel=True)
    http.pair = _Pair()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_as_caller, jwt, call, {"label": "pair"}) for jwt in ("alice.jwt", "bob.jwt")]
        assert [f.result(20)["result"] for f in futures] == ["ok:pair"] * 2
    assert sorted(http.calls()) == ["Bearer alice.jwt", "Bearer bob.jwt"]


def test_oauth_server_is_not_given_the_forwarded_auth(probe):
    from tools.mcp.forward_jwt import build_forward_jwt_auth

    _http, connect = probe
    server, _call = connect()
    assert type(server._build_forward_jwt_auth()) is type(build_forward_jwt_auth())
    server._auth_type = "oauth"
    try:
        assert server._build_forward_jwt_auth() is None
    finally:
        server._auth_type = "forward_jwt"


def test_refused_jwt_fails_fast_as_the_callers_and_spares_the_shared_server(probe):
    from tools.mcp import client as core
    from tools.mcp.scope import _resolve_server_key

    http, connect = probe
    server, call = connect()
    started = time.monotonic()
    refused = _as_caller("bad", call, {"label": "r"})
    assert time.monotonic() - started < 5, "a refused forwarded JWT must not ride out the tool timeout"
    assert refused.get("needs_reauth") is True, refused
    assert "forwarded JWT" in refused["error"] and "hermes mcp login" not in refused["error"], refused
    assert http.calls() == ["Bearer bad"], "a refused forwarded JWT must not be retried"
    assert core._server_error_counts.get(_resolve_server_key("jwt-probe"), 0) == 0, "breaker struck"
    assert not server._credentials_rejection_recorded()
    # the next caller on the same shared connection is unaffected
    assert _as_caller("alice.jwt", call, {"label": "after"})["result"] == "ok:after"
    assert http.calls()[-1] == "Bearer alice.jwt"


def test_transient_503_is_not_reported_as_a_refused_jwt(probe):
    _http, connect = probe
    _server, call = connect()
    result = _as_caller("flaky", call, {"label": "t"})
    assert "error" in result and not result.get("needs_reauth"), result
    assert "forwarded JWT" not in result["error"], result


def test_agent_parallel_batch_forwards_the_turns_jwt(probe):
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall

    http, connect = probe
    connect(parallel=True)
    calls = [(TOOL, {"label": label}) for label in ("a", "b")]
    script = [ToolCall(*calls[0], parallel=[calls[1]]), Text("done")]
    with FakeLLMServer(script) as llm:
        agent = AIAgent(model="fake-model", provider="custom", api_mode="chat_completions",
                        api_key="test-key", base_url=llm.base_url, quiet_mode=True,
                        skip_context_files=True, skip_memory=True, max_iterations=4,
                        enabled_toolsets=["mcp-jwt-probe"])
        result = _as_caller("turn.jwt", agent.run_conversation, "Run both probes")
        assert result["final_response"] == "done", result
    assert http.calls() == ["Bearer turn.jwt", "Bearer turn.jwt"]
