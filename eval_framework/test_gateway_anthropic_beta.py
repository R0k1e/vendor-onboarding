"""Claude Code's ``anthropic-beta`` header reaches the Anthropic API unchanged."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]

_SSE = (
    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message",'
    '"role":"assistant","model":"m","content":[],"stop_reason":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n'
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _fake_anthropic(seen: list[dict]) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # noqa: D401 - silence
            pass

        def do_GET(self):
            body = json.dumps({"id": "m", "max_tokens": 64}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            seen.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(self.rfile.read(length) or b"{}"),
                }
            )
            data = _SSE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_claude_code_beta_header_is_forwarded_and_context_editing_stays_off(tmp_path):
    seen: list[dict] = []
    upstream = _fake_anthropic(seen)
    port = _free_port()
    env = {
        k: v for k, v in os.environ.items()
        if not k.lower().endswith("_proxy") and not k.startswith("VENDOR_GATEWAY_")
    }
    gateway = subprocess.Popen(
        [
            sys.executable, "-m", "eval_framework.backends.inference_gateway",
            "--upstream", "anthropic",
            "--upstream-base-url", f"http://127.0.0.1:{upstream.server_address[1]}",
            "--upstream-api-key", "test-key",
            "--port", str(port),
            "--auth-token", "tok",
            "--default-model", "claude-test",
            "--descriptor", str(tmp_path / "gw.json"),
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("gateway did not start")
        reply = httpx.post(
            f"http://127.0.0.1:{port}/v1/messages",
            headers={
                "Authorization": "Bearer tok",
                "anthropic-version": "2023-06-01",
                "anthropic-beta": "interleaved-thinking-2025-05-14,context-management-2025-06-27",
            },
            json={
                "model": "claude-test",
                "max_tokens": 16,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
                "context_management": {"edits": []},
            },
            timeout=30,
        )
        assert reply.status_code == 200
    finally:
        gateway.terminate()
        gateway.wait(timeout=10)
        upstream.shutdown()

    posts = [r for r in seen if r["path"].endswith("/v1/messages")]
    assert posts, "no request reached the upstream"
    headers = posts[0]["headers"]
    assert headers["anthropic-beta"] == (
        "interleaved-thinking-2025-05-14,context-management-2025-06-27"
    )
    assert headers["x-api-key"] == "test-key"
    assert "authorization" not in headers
    assert "context_management" not in posts[0]["body"]
