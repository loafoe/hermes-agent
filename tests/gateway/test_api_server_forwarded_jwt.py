"""API-server caller-credential forwarding (fork): X-MCP-Authorization, X-LLM-Authorization, forward_caller_jwt.

Split out of ``test_api_server.py`` (its FILE_LINES cap may not grow). Helpers are copies of that
file's, so this module stands alone.
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


def _make_routing_adapter(routes) -> APIServerAdapter:
    """Create an adapter with model_routes configured."""
    config = PlatformConfig(enabled=True, extra={"model_routes": routes})
    return APIServerAdapter(config)


def _patch_create_agent_runtime(monkeypatch, captured: dict, fake_agent_cls):
    """Stub out every external dependency of _create_agent."""
    monkeypatch.setattr("run_agent.AIAgent", fake_agent_cls)
    monkeypatch.setattr(
        "gateway.run._resolve_runtime_agent_kwargs",
        lambda: {
            "provider": "openrouter",
            "api_key": "sk-global",
            "base_url": "https://openrouter.ai/api/v1",
            "api_mode": "chat_completions",
        },
    )
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "global/model")
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr(
        "gateway.run.GatewayRunner._load_reasoning_config", staticmethod(lambda model="": {})
    )
    monkeypatch.setattr(
        "gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None)
    )
    monkeypatch.setattr("gateway.run._current_max_iterations", lambda: 90)
    monkeypatch.setattr("tools.toolsets._get_platform_tools", lambda *_: set())


class TestForwardedMCPJWT:
    def test_extract_returns_none_when_header_absent(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {}
        assert adapter._extract_forwarded_mcp_jwt(mock_request) is None

    def test_extract_strips_bearer_prefix(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {"X-MCP-Authorization": "Bearer eyJ.example.jwt"}
        assert adapter._extract_forwarded_mcp_jwt(mock_request) == "eyJ.example.jwt"

    def test_extract_accepts_raw_token_without_bearer_prefix(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {"X-MCP-Authorization": "eyJ.example.jwt"}
        assert adapter._extract_forwarded_mcp_jwt(mock_request) == "eyJ.example.jwt"

    def test_extract_rejects_control_characters(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {"X-MCP-Authorization": "Bearer bad\r\ntoken"}
        assert adapter._extract_forwarded_mcp_jwt(mock_request) is None

    def test_extract_is_independent_of_check_auth(self):
        """X-MCP-Authorization is captured regardless of the gateway's own
        API-key auth outcome — _check_auth is a separate, unmodified gate."""
        config = PlatformConfig(enabled=True, extra={"key": "sk-test123"})
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {
            "Authorization": "Bearer wrong-key",
            "X-MCP-Authorization": "Bearer forwarded-jwt",
        }
        assert adapter._check_auth(mock_request) is not None  # still rejected
        assert adapter._extract_forwarded_mcp_jwt(mock_request) == "forwarded-jwt"  # still captured

    def test_bind_api_server_session_threads_mcp_jwt(self):
        from gateway.session_context import clear_session_vars, get_session_mcp_jwt

        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        tokens = adapter._bind_api_server_session(mcp_jwt="forwarded-jwt")
        try:
            assert get_session_mcp_jwt() == "forwarded-jwt"
        finally:
            clear_session_vars(tokens)

    def test_bind_api_server_session_defaults_mcp_jwt_to_none(self):
        from gateway.session_context import clear_session_vars, get_session_mcp_jwt

        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        tokens = adapter._bind_api_server_session()
        try:
            assert get_session_mcp_jwt() is None
        finally:
            clear_session_vars(tokens)

    def test_run_agent_binds_mcp_jwt_inside_executor(self, monkeypatch):
        """_run_agent must re-bind the JWT inside the run_in_executor thread,
        the same way it already re-binds request_profile — ContextVars set
        on the event-loop thread do not automatically follow into the
        executor thread."""
        from gateway.session_context import get_session_mcp_jwt

        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)

        observed = {}

        class _FakeAgent:
            def run_conversation(self, **kwargs):
                observed["mcp_jwt"] = get_session_mcp_jwt()
                return {"final_response": "ok", "session_id": "s1"}

            session_prompt_tokens = 0
            session_completion_tokens = 0
            session_total_tokens = 0

        monkeypatch.setattr(adapter, "_create_agent", lambda **kw: _FakeAgent())

        async def _drive():
            return await adapter._run_agent(
                user_message="hi",
                conversation_history=[],
                session_id="s1",
                forwarded_mcp_jwt="forwarded-jwt-value",
            )

        asyncio.run(_drive())
        assert observed["mcp_jwt"] == "forwarded-jwt-value"

    def test_run_agent_without_forwarded_jwt_binds_none(self, monkeypatch):
        from gateway.session_context import get_session_mcp_jwt

        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)

        observed = {}

        class _FakeAgent:
            def run_conversation(self, **kwargs):
                observed["mcp_jwt"] = get_session_mcp_jwt()
                return {"final_response": "ok", "session_id": "s1"}

            session_prompt_tokens = 0
            session_completion_tokens = 0
            session_total_tokens = 0

        monkeypatch.setattr(adapter, "_create_agent", lambda **kw: _FakeAgent())

        async def _drive():
            return await adapter._run_agent(
                user_message="hi",
                conversation_history=[],
                session_id="s1",
            )

        asyncio.run(_drive())
        assert observed["mcp_jwt"] is None

    def test_chat_completions_forwards_mcp_jwt_to_agent(self):
        """End-to-end: X-MCP-Authorization on the HTTP request is observable
        via get_session_mcp_jwt() inside the agent's run_conversation call."""
        from gateway.session_context import get_session_mcp_jwt

        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)

        observed = {}

        class _FakeAgent:
            def run_conversation(self, **kwargs):
                observed["mcp_jwt"] = get_session_mcp_jwt()
                return {"final_response": "ok", "session_id": "s1"}

            session_prompt_tokens = 0
            session_completion_tokens = 0
            session_total_tokens = 0

        adapter._create_agent = lambda **kw: _FakeAgent()

        app = web.Application()
        app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)

        async def _drive():
            server = TestServer(app)
            await server.start_server()
            client = TestClient(server)
            try:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}]},
                    headers={"X-MCP-Authorization": "Bearer e2e-forwarded-jwt"},
                )
                assert resp.status == 200
            finally:
                await client.close()

        asyncio.run(_drive())
        assert observed["mcp_jwt"] == "e2e-forwarded-jwt"


class TestModelRoutesForwardCallerJwt:
    def test_forward_caller_jwt_flag_is_parsed_as_bool(self):
        routes = {
            "gateway-model": {
                "model": "anthropic.claude-sonnet-4-6",
                "forward_caller_jwt": True,
            }
        }
        adapter = _make_routing_adapter(routes)
        assert adapter._model_routes["gateway-model"]["forward_caller_jwt"] is True

    def test_forward_caller_jwt_defaults_to_absent(self):
        routes = {"plain": {"model": "openai/gpt-5"}}
        adapter = _make_routing_adapter(routes)
        assert "forward_caller_jwt" not in adapter._model_routes["plain"]

    def test_forward_caller_jwt_false_is_dropped_not_stored_as_false(self):
        """Matches the existing allowed_keys behavior: falsy/absent values
        are omitted from the route dict entirely, not stored as False —
        keeps `route.get("forward_caller_jwt")` truthy-checkable everywhere
        without a second `is True` guard at every call site."""
        routes = {"plain": {"model": "openai/gpt-5", "forward_caller_jwt": False}}
        adapter = _make_routing_adapter(routes)
        assert "forward_caller_jwt" not in adapter._model_routes["plain"]

    def test_forward_caller_jwt_truthy_string_yaml_value(self):
        """YAML `forward_caller_jwt: "true"` (a string) must not be trusted
        as a bool without normalization — guards against a config typo
        silently forwarding nothing while looking configured."""
        routes = {"plain": {"model": "openai/gpt-5", "forward_caller_jwt": "true"}}
        adapter = _make_routing_adapter(routes)
        assert adapter._model_routes["plain"]["forward_caller_jwt"] is True


class TestForwardedLLMJWT:
    def test_extract_returns_none_when_header_absent(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {}
        assert adapter._extract_forwarded_llm_jwt(mock_request) is None

    def test_extract_strips_bearer_prefix(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {"X-LLM-Authorization": "Bearer eyJ.example.jwt"}
        assert adapter._extract_forwarded_llm_jwt(mock_request) == "eyJ.example.jwt"

    def test_extract_accepts_raw_token_without_bearer_prefix(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {"X-LLM-Authorization": "eyJ.example.jwt"}
        assert adapter._extract_forwarded_llm_jwt(mock_request) == "eyJ.example.jwt"

    def test_extract_rejects_control_characters(self):
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {"X-LLM-Authorization": "Bearer bad\r\ntoken"}
        assert adapter._extract_forwarded_llm_jwt(mock_request) is None

    def test_extract_is_independent_of_check_auth(self):
        """X-LLM-Authorization is captured regardless of the gateway's own
        API-key auth outcome — _check_auth is a separate, unmodified gate."""
        config = PlatformConfig(enabled=True, extra={"key": "sk-test123"})
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {
            "Authorization": "Bearer wrong-key",
            "X-LLM-Authorization": "Bearer forwarded-jwt",
        }
        assert adapter._check_auth(mock_request) is not None  # still rejected
        assert adapter._extract_forwarded_llm_jwt(mock_request) == "forwarded-jwt"  # still captured

    def test_extract_is_independent_of_mcp_jwt_header(self):
        """X-LLM-Authorization and X-MCP-Authorization are two separate,
        independently-configured forwarding targets — this feature never
        reads the MCP header, even if only that one is present."""
        config = PlatformConfig(enabled=True)
        adapter = APIServerAdapter(config)
        mock_request = MagicMock()
        mock_request.headers = {"X-MCP-Authorization": "Bearer mcp-only-jwt"}
        assert adapter._extract_forwarded_llm_jwt(mock_request) is None


class TestForwardCallerJwtToProvider:
    """route['forward_caller_jwt'] substitutes the caller's X-LLM-Authorization
    JWT for the route's configured api_key when building the per-request agent."""

    def _make_adapter_with_route(self, route_extra, monkeypatch, captured):
        routes = {
            "gateway-model": {
                "model": "anthropic.claude-sonnet-4-6",
                "api_key": "static-configured-key",
                "base_url": "https://agentgateway.internal/v1",
                **route_extra,
            }
        }
        adapter = _make_routing_adapter(routes)

        class _FakeAgent:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        _patch_create_agent_runtime(monkeypatch, captured, _FakeAgent)
        return adapter

    def test_forward_caller_jwt_replaces_static_api_key_when_header_present(self, monkeypatch):
        captured = {}
        adapter = self._make_adapter_with_route(
            {"forward_caller_jwt": True}, monkeypatch, captured
        )
        route = adapter._resolve_route("gateway-model")
        adapter._create_agent(route=route, forwarded_llm_jwt="caller.jwt.value")
        assert captured["api_key"] == "caller.jwt.value"

    def test_forward_caller_jwt_false_keeps_static_api_key(self, monkeypatch):
        captured = {}
        adapter = self._make_adapter_with_route({}, monkeypatch, captured)
        route = adapter._resolve_route("gateway-model")
        adapter._create_agent(route=route, forwarded_llm_jwt="caller.jwt.value")
        assert captured["api_key"] == "static-configured-key"

    def test_forward_caller_jwt_true_but_no_header_falls_back_to_static_key(self, monkeypatch):
        """A route opted in to forwarding, but this particular caller sent no
        X-LLM-Authorization header — must not silently drop auth entirely."""
        captured = {}
        adapter = self._make_adapter_with_route(
            {"forward_caller_jwt": True}, monkeypatch, captured
        )
        route = adapter._resolve_route("gateway-model")
        adapter._create_agent(route=route, forwarded_llm_jwt=None)
        assert captured["api_key"] == "static-configured-key"

    def test_no_route_forward_caller_jwt_is_a_no_op(self, monkeypatch):
        """Global-default (no model_routes match) path must be completely
        unaffected by a caller JWT arriving on the request."""
        captured = {}
        _patch_create_agent_runtime(monkeypatch, captured, type("FakeAgent", (), {
            "__init__": lambda self, **kwargs: captured.update(kwargs)
        }))
        adapter = _make_routing_adapter({})
        adapter._create_agent(route=None, forwarded_llm_jwt="caller.jwt.value")
        assert captured["api_key"] == "sk-global"
