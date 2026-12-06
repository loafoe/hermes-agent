"""X-MCP-Authorization end to end (fork): API request -> gateway daemon -> agent turn -> MCP wire.

A real ``gateway.run`` daemon, a real Streamable HTTP MCP server configured ``auth: forward_jwt``
and a local model stub that calls that server's tool. The JWT the API caller sent must reach the
MCP server on that tool call, and on nothing else the connection sends.
"""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import threading

import aiohttp

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon
from tests.tools.mcp.test_mcp_forward_jwt_http import TOOL, _JwtProbe


class ToolCallingModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages', [])
        offered = sorted(t['function']['name'] for t in body.get('tools') or [])
        self.server.tools.append(offered)
        last = messages[-1] if messages else {}
        message = {'role': 'assistant', 'content': 'WIRE_DONE'}
        if last.get('role') != 'tool' and 'CALL_MCP' in json.dumps(last):
            # tool_search (default auto) offers MCP tools through the tool_call bridge, as in production
            name, args = TOOL, {'label': 'wire'}
            if TOOL not in offered:
                name, args = 'tool_call', {'name': TOOL, 'arguments': args}
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'call_mcp', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}
        finish = 'tool_calls' if 'tool_calls' in message else 'stop'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if body.get('stream') else 'application/json')
        self.end_headers()
        if body.get('stream'):
            delta = dict(message)
            if 'tool_calls' in delta:
                delta['tool_calls'][0]['index'] = 0
            data = {'id': 'wire', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
            self.wfile.write(('data: ' + json.dumps(data) + '\n\ndata: [DONE]\n\n').encode())
        else:
            self.wfile.write(json.dumps({'id': 'wire', 'choices': [
                {'index': 0, 'message': message, 'finish_reason': finish}]}).encode())


async def _sse_events(response):
    name = None
    async for raw in response.content:
        line = raw.decode().rstrip('\n')
        if line.startswith('event: '):
            name = line[len('event: '):]
        elif line.startswith('data: '):
            yield name, json.loads(line[len('data: '):])
            name = None


def test_session_stream_forwards_the_callers_jwt_to_a_forward_jwt_mcp_server(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700); user.mkdir()
    mcp = _JwtProbe().start()
    model = ThreadingHTTPServer(('127.0.0.1', 0), ToolCallingModel)
    model.tools = []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{model.server_port}/v1'
    cfg = {'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
           'gateway': {'platforms': {'api_server': {'enabled': True, 'port': port, 'host': '127.0.0.1'}},
                       'multiplex_profiles': False},
           'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)},
           'mcp_servers': {'jwt-probe': {'url': mcp.url, 'auth': 'forward_jwt', 'keepalive_interval': 0}},
           'platform_toolsets': {'api_server': ['mcp-jwt-probe']}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    env = {**child_env()}
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, API_SERVER_KEY='wire-daemon-secret',
               API_SERVER_ENABLED='true', API_SERVER_PORT=str(port), PYTHONUNBUFFERED='1')

    async def exercise():
        auth = {'Authorization': 'Bearer wire-daemon-secret'}
        api = f'http://127.0.0.1:{port}'
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as client:
            async with client.post(api + '/api/sessions', json={'id': 'wire-session'}, headers=auth) as created:
                assert created.status in (200, 201), await created.text()
            for jwt in ('caller-mcp-jwt', 'second-caller-jwt'):
                headers = {**auth, 'X-MCP-Authorization': 'Bearer ' + jwt, 'X-Hermes-User-Id': jwt + '@example.com'}
                seen = []
                async with client.post(api + '/api/sessions/wire-session/chat/stream', headers=headers,
                                       json={'message': 'CALL_MCP'}) as stream:
                    assert stream.status == 200, await stream.text()
                    async for name, _data in _sse_events(stream):
                        seen.append(name)
                        if name == 'done':
                            break
                assert 'run.completed' in seen, seen
            unauthenticated = {**auth}
            async with client.post(api + '/api/sessions/wire-session/chat/stream', headers=unauthenticated,
                                   json={'message': 'CALL_MCP'}) as stream:
                assert stream.status == 200, await stream.text()
                async for name, _data in _sse_events(stream):
                    if name == 'done':
                        break
    try:
        with daemon(root, home, env, barrier=False):
            asyncio.run(asyncio.wait_for(exercise(), 120))
        assert any(TOOL in names or 'tool_call' in names for names in model.tools), model.tools
        assert mcp.calls() == ['Bearer caller-mcp-jwt', 'Bearer second-caller-jwt', ''], mcp.seen
        assert mcp.non_calls() and all(a == '' for _m, a in mcp.non_calls()), mcp.non_calls()
    finally:
        model.shutdown(); model.server_close()
        mcp.stop()
