"""L5 ``AgentSession`` protocol matrix for the four HOST_ENVIRONMENT backends.

``test_agent_filesystem_isolation.py`` covers L4 (what each backend's runtime can
see on disk) for the same four backends.  Nothing covered L5: that
``start_agent_session`` hands back an object which honours the protocol declared
at ``eval_framework/agent_session.py:163-201`` — one turn per delivery, aligned
slot dispositions, typed stats, *incremental* telemetry, and an idempotent
``close``.  That is the surface the benchmark driver actually consumes
(``simulator.py:1214``/``1289``/``1006``), so a backend can pass every existing
test and still be undrivable.

Each backend is driven through a fake CLI that reproduces only its output
contract; the real session, turn parsing, stats merging and telemetry cursors
all run.  Three isolation seams are stubbed because they hard-require bubblewrap
(``agent_filesystem.py:146-150`` and ``242-244``), which does not exist on macOS:

* ``isolated_agent_command`` -> identity (codex has its own
  ``CodexBackend._isolated_turn_command`` with a private ``bwrap`` lookup at
  ``codex_backend.py:645``, so that method is the codex seam instead);
* ``install_agent_tool_shell`` -> a plain ``/bin/sh`` trampoline;
* ``provision_agent_mailbox`` -> a no-op: mailbox provisioning is tested by the
  mailbox runtime tests, while this matrix focuses on the AgentSession
  lifecycle and does not recreate a private mailbox transport.

``isolated_agent_environment`` is deliberately left alone so the env allowlist
still applies.  Codex has no shared equivalent: its private
``_isolated_environment`` both allowlists *and* rewrites the two mounted host
paths to their in-namespace names, so the wrapper below keeps the real
allowlisting and only undoes the path rewrite.

The second half of the file covers one specific L5 disposition across the same
four backends: what a turn looks like when the *model provider* refuses.  That
belongs here rather than in a file of its own because it is a statement about
the four backends agreeing, and the fakes and seam stubs it needs are the ones
above.  A comparison in which one backend reports an outage as agent output and
another as infrastructure is not a comparison.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from eval_framework.agent_session import (
    FATAL_AGENT_TURN_STATUSES,
    AgentDelivery,
    AgentDeliveryResult,
    AgentSlotResult,
    AgentStats,
    AgentTelemetryBatch,
    AgentTurn,
    AgentTurnStatus,
    deliver_agent_slot,
    drain_agent_telemetry,
    is_fatal_agent_turn_status,
    slot_session_ids,
)
from eval_framework.backends import (
    claude_code_backend,
    codex_backend,
    hermes_backend,
    openclaw_backend,
)
from eval_framework.backends.claude_code_backend import (
    ClaudeCodeAgentSession,
    ClaudeCodeBackend,
)
from eval_framework.backends.codex_backend import CodexAgentSession, CodexBackend
from eval_framework.backends.hermes_backend import HermesAgentSession, HermesBackend
from eval_framework.backends.openclaw_backend import (
    OpenClawAgentSession,
    OpenClawBackend,
)
from eval_framework.backends.provider_failure import (
    empty_completion_flags,
    provider_failure_kind_for_http_status,
)


BACKEND_NAMES = ("codex", "claude", "openclaw", "hermes")

def _mail_env(tmp_path: Path) -> dict[str, str]:
    """The mailbox handover the benchmark driver builds (``simulator.py:853``).

    ``SSL_CERT_FILE`` is load-bearing: codex, claude and openclaw only stand up
    the mail CLI proxy when the handover carries a CA, so without it ``close``
    would have no mailbox capability to release.
    """

    ca_cert = tmp_path / "mail-ca.pem"
    ca_cert.write_text("test-ca\n", encoding="utf-8")
    return {
        "EMAIL_ADDRESS": "procurement@meridian-supply.com",
        "EMAIL_PASSWORD": "mailbox-password",
        "EMAIL_IMAP_HOST": "127.0.0.1",
        "EMAIL_IMAP_PORT": "1993",
        "EMAIL_SMTP_HOST": "127.0.0.1",
        "EMAIL_SMTP_PORT": "1587",
        "SSL_CERT_FILE": str(ca_cert),
    }


# --------------------------------------------------------------------------
# Fake CLIs.  Each reproduces the output contract its backend parses, and
# nothing else; the shapes follow the fakes in test_agent_filesystem_isolation.py
# (claude/openclaw) and test_hermes_agent_session.py (hermes).
# --------------------------------------------------------------------------

_FAKE_CODEX = '''\
import json
import sys

message = sys.stdin.read().strip()
print(json.dumps({"type": "session.created", "session_id": "codex-fake-session"}))
print(
    json.dumps(
        {
            "type": "item.completed",
            "item": {"text": "turn:" + message},
            "usage": {"input_tokens": 11, "output_tokens": 3},
        }
    )
)
'''

_FAKE_CLAUDE = '''\
import json
import sys

message = sys.stdin.read().strip()
print(
    json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "result": "turn:" + message,
            "session_id": "claude-fake-session",
            "num_turns": 1,
            "usage": {
                "input_tokens": 11,
                "output_tokens": 3,
                "cache_read_input_tokens": 5,
            },
        }
    )
)
'''

_OPENCLAW_GATEWAY_PREAMBLE = '''\
import json
import os
import socket
import sys

argv = sys.argv[1:]

# The backend runs turns through a resident gateway, so the fake has to be one:
# a fake that exits on ``gateway run`` reports "gateway exited before it
# listened" and no turn ever happens.  The port comes from the config the
# backend wrote, which is exactly where the real CLI looks for it.
if argv[:2] == ["gateway", "run"]:
    config = json.loads(open(os.environ["OPENCLAW_CONFIG_PATH"]).read())
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", int(config["gateway"]["port"])))
    listener.listen(8)
    while True:
        conn, _ = listener.accept()
        conn.close()

'''


_FAKE_OPENCLAW = _OPENCLAW_GATEWAY_PREAMBLE + '''\
message = argv[argv.index("--message") + 1] if "--message" in argv else ""
print(
    json.dumps(
        {
            "payloads": [{"text": "turn:" + message}],
            "sessionId": "openclaw-fake-session",
            "usage": {"input_tokens": 11, "output_tokens": 3},
        }
    )
)
'''

_FAKE_HERMES = '''\
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = os.environ["API_SERVER_HOST"]
PORT = int(os.environ["API_SERVER_PORT"])
KEY = os.environ["API_SERVER_KEY"]


COMPLETIONS = [0]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        return

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        # Where the real gateway reports its session.  The body's ``id`` is the
        # per-response completion id and is a different value every turn.
        self.send_header("X-Hermes-Session-Id", "hermes-fake-session")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json(404, {"error": "unknown route"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        if self.headers.get("Authorization") != "Bearer " + KEY:
            self._json(401, {"error": "unauthorized"})
            return
        request = json.loads(raw.decode() or "{}")
        content = request["messages"][-1]["content"]
        COMPLETIONS[0] += 1
        self._json(
            200,
            {
                "id": "chatcmpl-%08d" % COMPLETIONS[0],
                "object": "chat.completion",
                "model": request.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "turn:" + content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            },
        )


server = ThreadingHTTPServer((HOST, PORT), Handler)
print("fake hermes gateway ready", flush=True)
server.serve_forever()
'''


# --------------------------------------------------------------------------
# Refusing-provider fakes.
#
# Each reproduces what the *real* CLI does when the model provider behind it
# refuses, captured by running the real claude / codex / openclaw binaries and
# the real hermes gateway against a stub provider that answers every model call
# with a chosen status.  What that exercise established, and what these fakes
# therefore encode:
#
#   claude    exit 1, one JSON result with `is_error: true`,
#             `terminal_reason: "api_error"` and `api_error_status: <n>`.
#   codex     exit 1, JSONL ending in `turn.failed`; the upstream status
#             survives for 401/402/429 and is *dropped* for 5xx, where codex
#             substitutes its own "high demand" prose.
#   openclaw  exit 1, **nothing at all on stdout**; the only evidence is its
#             own `[model-fetch]` / `[<api>-transport]` logs and
#             `embedded run agent end: ... isError=true`.
#   hermes    **HTTP 200** with the refusal as assistant content -- covered in
#             test_hermes_agent_session.py; here only enough of it to prove the
#             four agree.
# --------------------------------------------------------------------------

_PROVIDER_MESSAGES = {
    401: "Invalid token",
    402: (
        "This request requires more credits, or fewer max_tokens. You requested "
        "up to 32000 tokens, but can only afford 0."
    ),
    429: "Rate limit exceeded: free-models-per-day",
    500: "Internal Server Error",
}
REFUSAL_STATUSES = tuple(sorted(_PROVIDER_MESSAGES))
PROVIDER_FAILURE_KINDS_BY_STATUS = {
    401: "entitlement_failure",
    402: "billing_failure",
    429: "provider_limit",
    500: "provider_unavailable",
}

_CODEX_ERROR_MESSAGES = {
    401: "unexpected status 401 Unauthorized: Invalid token, url: http://127.0.0.1:9/v1/responses",
    402: (
        "unexpected status 402 Payment Required: This request requires more "
        "credits, or fewer max_tokens. You requested up to 32000 tokens, but can "
        "only afford 0., url: http://127.0.0.1:9/v1/responses"
    ),
    429: "exceeded retry limit, last status: 429 Too Many Requests",
    # Codex replaces a persistent 5xx with prose of its own that carries neither
    # the status nor any billing/quota word.  Its retry-exhaustion wording is
    # the only thing left that identifies the failure as a model call.
    500: "We're currently experiencing high demand, which may cause temporary errors.",
}

_REFUSING_CODEX = '''\
import json
import sys

sys.stdin.read()
MESSAGE = __MESSAGE__
print(json.dumps({"type": "thread.started", "thread_id": "codex-fake-session"}))
print(json.dumps({"type": "turn.started"}))
for attempt in range(1, 6):
    print(json.dumps({"type": "error", "message": "Reconnecting... %d/5 (%s)" % (attempt, MESSAGE)}))
print(json.dumps({"type": "error", "message": MESSAGE}))
print(json.dumps({"type": "turn.failed", "error": {"message": MESSAGE}}))
raise SystemExit(1)
'''

_REFUSING_CLAUDE = '''\
import json
import sys

sys.stdin.read()
print(
    json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": True,
            "terminal_reason": "api_error",
            "api_error_status": __STATUS__,
            "result": __RESULT__,
            "session_id": "claude-fake-session",
            "num_turns": 1,
            "total_cost_usd": 0,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
    )
)
raise SystemExit(1)
'''

_REFUSING_OPENCLAW = '''\
import sys

STATUS = __STATUS__
MESSAGE = __MESSAGE__
sys.stderr.write(
    "[provider-transport-fetch] [model-fetch] start provider=openai "
    "api=openai-responses model=gpt-5.5 method=POST "
    "url=http://127.0.0.1:9/v1/responses timeoutMs=undefined proxy=none "
    "policy=custom\\n"
)
sys.stderr.write(
    "[provider-transport-fetch] [model-fetch] response provider=openai "
    "api=openai-responses model=gpt-5.5 status=%d elapsedMs=12 "
    "contentType=application/json\\n" % STATUS
)
sys.stderr.write(
    "[openai-transport] [responses] error provider=openai api=openai-responses "
    "model=gpt-5.5 name=Error status=%d code=%d type=invalid_request_error "
    "message=%d %s\\n" % (STATUS, STATUS, STATUS, MESSAGE)
)
sys.stderr.write(
    "[agent/embedded] embedded run agent end: runId=openclaw-fake-run "
    "sessionId=openclaw-fake-session isError=true model=gpt-5.5 provider=openai "
    "error=the provider refused rawError=%d %s\\n" % (STATUS, MESSAGE)
)
raise SystemExit(1)
'''

_REFUSING_HERMES = '''\
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = os.environ["API_SERVER_HOST"]
PORT = int(os.environ["API_SERVER_PORT"])
KEY = os.environ["API_SERVER_KEY"]
SUMMARY = __SUMMARY__


COMPLETIONS = [0]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        return

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        # Where the real gateway reports its session.  The body's ``id`` is the
        # per-response completion id and is a different value every turn.
        self.send_header("X-Hermes-Session-Id", "hermes-fake-session")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json(404, {"error": "unknown route"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if self.headers.get("Authorization") != "Bearer " + KEY:
            self._json(401, {"error": "unauthorized"})
            return
        COMPLETIONS[0] += 1
        # HTTP 200.  Nothing at the transport layer is wrong.
        self._json(
            200,
            {
                "id": "chatcmpl-%08d" % COMPLETIONS[0],
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": SUMMARY},
                        "finish_reason": "error",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "hermes": {
                    "completed": False,
                    "partial": False,
                    "failed": True,
                    "error": SUMMARY,
                    "error_code": "agent_error",
                },
            },
        )


server = ThreadingHTTPServer((HOST, PORT), Handler)
print("fake hermes gateway ready", flush=True)
server.serve_forever()
'''


def _refusing_cli_body(backend: str, status: int) -> str:
    message = _PROVIDER_MESSAGES[status]
    if backend == "codex":
        return _REFUSING_CODEX.replace(
            "__MESSAGE__", json.dumps(_CODEX_ERROR_MESSAGES[status])
        )
    if backend == "claude":
        return _REFUSING_CLAUDE.replace("__STATUS__", str(status)).replace(
            "__RESULT__", json.dumps(f"API Error: {status} {message}")
        )
    if backend == "openclaw":
        return _REFUSING_OPENCLAW.replace("__STATUS__", str(status)).replace(
            "__MESSAGE__", json.dumps(message)
        )
    return _REFUSING_HERMES.replace(
        "__SUMMARY__", json.dumps(f"HTTP {status}: {message}")
    )


def _write_fake_cli(path: Path, body: str) -> Path:
    """Write an executable fake with an absolute interpreter.

    The shebang is ``sys.executable`` rather than ``/usr/bin/env python3``: the
    isolated environments deliberately rewrite ``PATH``, so a PATH-resolved
    interpreter would make the fake's launch depend on the very allowlist under
    test.
    """

    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


# --------------------------------------------------------------------------
# Stubs for the three bubblewrap-bound seams.
# --------------------------------------------------------------------------


def _stub_tool_shell(
    *,
    workdir: Path,
    env: Any,
    executable_name: str = "bash",
    agent_workdir: str | Path | None = None,
    extra_dirs: Any = (),
    trace_path: str | Path | None = None,
) -> Path:
    del agent_workdir, extra_dirs, trace_path
    shell_dir = Path(workdir) / ".agent" / "shell"
    shell_dir.mkdir(parents=True, exist_ok=True)
    shell_path = shell_dir / executable_name
    shell_path.write_text('#!/bin/sh\nexec /bin/sh "$@"\n', encoding="utf-8")
    shell_path.chmod(0o755)
    return shell_path


def _patch_shared_seams(monkeypatch, module, *, tool_shell: bool) -> None:
    # The CLI baselines now provision the original Himalaya binary through the
    # shared mailbox runtime.  Do not resurrect the removed proxy seam here;
    # this matrix only needs a valid agent environment and session lifecycle.
    monkeypatch.setattr(module, "provision_agent_mailbox", lambda **kwargs: None)
    if hasattr(module, "isolated_agent_command"):
        monkeypatch.setattr(
            module, "isolated_agent_command", lambda command, **kwargs: list(command)
        )
        # Undo the *path rewrite* the environment does, and only that -- the same
        # trick the codex case below already uses, and for the same reason.  With
        # the namespace stubbed out, a variable pointing at ``/openclaw`` names a
        # directory that does not exist; the allowlist itself must stay real.
        # Nothing read a file through a translated variable until OpenClaw's
        # resident gateway had to load its config, which then failed with
        # "No such file or directory: /openclaw/openclaw.json" against a config
        # sitting on disk the whole time.
        if hasattr(module, "isolated_agent_environment"):
            real_environment = module.isolated_agent_environment

            def _host_environment(env, *, home, workdir, translations=(), **kwargs):
                allowlisted = real_environment(
                    env, home=home, workdir=workdir, translations=translations, **kwargs
                )
                # Prefix-anchored, longest first: a blind ``str.replace`` turns
                # ``/openclaw/openclaw.json`` into ``<home>/<home>.json``,
                # because the mount name also occurs inside the file name.
                undo = sorted(
                    ((target, str(source)) for source, target in translations),
                    key=lambda item: len(item[0]),
                    reverse=True,
                )
                restored = {}
                for key, value in allowlisted.items():
                    for target, source in undo:
                        if value == target:
                            value = source
                            break
                        if value.startswith(target + "/"):
                            value = source + value[len(target):]
                            break
                    restored[key] = value
                restored.setdefault("PATH", os.environ.get("PATH", "/usr/bin:/bin"))
                return restored

            monkeypatch.setattr(module, "isolated_agent_environment", _host_environment)
    if tool_shell:
        monkeypatch.setattr(module, "install_agent_tool_shell", _stub_tool_shell)
# --------------------------------------------------------------------------
# Telemetry seeds: backend-native artifacts each drain implementation reads.
# --------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def _seed_codex_telemetry(home: Path, *, index: int) -> None:
    _write_jsonl(
        home / "sessions" / "2026" / "08" / "07" / "rollout-fake.jsonl",
        [
            {
                "type": "event_msg",
                "timestamp": f"2026-08-07T09:0{index}:00Z",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "model_context_window": 400000,
                        "last_token_usage": {
                            "input_tokens": 100 * index,
                            "cached_input_tokens": 5,
                            "output_tokens": 10,
                        },
                        "total_token_usage": {
                            "input_tokens": 100 * index,
                            "cached_input_tokens": 5,
                            "output_tokens": 10,
                        },
                    },
                },
            },
            {
                "type": "event_msg",
                "timestamp": f"2026-08-07T09:0{index}:30Z",
                "payload": {"type": "context_compacted"},
            },
        ],
    )


def _seed_claude_telemetry(home: Path, *, index: int) -> None:
    _write_jsonl(
        home / "projects" / "benchmark-project" / "transcript.jsonl",
        [
            {
                "type": "assistant",
                "sessionId": "claude-fake-session",
                "requestId": f"req-{index}",
                "timestamp": f"2026-08-07T09:0{index}:00Z",
                "message": {
                    "id": f"msg-{index}",
                    "usage": {
                        "input_tokens": 100 * index,
                        "cache_read_input_tokens": 5,
                        "output_tokens": 10,
                    },
                },
            },
            {
                "type": "system",
                "subtype": "compact_boundary",
                "sessionId": "claude-fake-session",
                "uuid": f"uuid-{index}",
                "timestamp": f"2026-08-07T09:0{index}:30Z",
                "compactMetadata": {
                    "trigger": "auto",
                    "preTokens": 120000,
                    "postTokens": 30000,
                    "durationMs": 1200,
                },
            },
        ],
    )


def _seed_openclaw_telemetry(home: Path, *, index: int) -> None:
    _write_jsonl(
        home / "state" / "sessions" / "openclaw-fake-session.jsonl",
        [
            {
                "type": "message",
                "id": f"m-{index}",
                "timestamp": f"2026-08-07T09:0{index}:00Z",
                "message": {
                    "role": "assistant",
                    "usage": {
                        "input_tokens": 100 * index,
                        "cached_input_tokens": 5,
                        "output_tokens": 10,
                    },
                },
            },
            {
                "type": "compaction",
                "id": f"c-{index}",
                "timestamp": f"2026-08-07T09:0{index}:30Z",
                "tokensBefore": 120000,
                "tokensAfter": 30000,
            },
        ],
    )


def _seed_hermes_telemetry(home: Path, *, index: int) -> None:
    sqlite3.connect(home / "state.db").close()
    log_path = home / "logs" / "agent.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        for line in (
            f"2026-08-07 09:0{index}:00.000 API call #{index}: "
            f"model=test in={100 * index} out=10",
            f"2026-08-07 09:0{index}:20.000 context compression started: "
            f"session=s{index} tokens=~120,000",
            f"2026-08-07 09:0{index}:30.000 context compression done: "
            f"session=s{index} tokens=~30,000",
        ):
            stream.write(line + "\n")


# --------------------------------------------------------------------------
# Per-backend harness construction.
# --------------------------------------------------------------------------


@dataclass
class _Case:
    """One backend wired to a fake CLI, ready to start protocol sessions."""

    name: str
    backend: Any
    plan: Any
    mail_env: dict[str, str]
    session_type: type
    home_key: str
    seed_telemetry: Callable[[Path, int], None]
    mail_env_error: str
    step_source: str
    native_session_id: str
    sessions: list[Any] = field(default_factory=list)
    release_check: Callable[[Any], None] = lambda session: None

    def start(self) -> Any:
        session = self.backend.start_agent_session(
            plan=self.plan, metadata={"mail_env": dict(self.mail_env)}
        )
        self.sessions.append(session)
        return session

    def home(self, session: Any) -> Path:
        return Path(str(session.extras()[self.home_key]))


def _plan(tmp_path: Path) -> SimpleNamespace:
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "private-canary.txt").write_text("private\n", encoding="utf-8")
    source_workdir = tmp_path / "source"
    source_workdir.mkdir()
    (source_workdir / "README.md").write_text("public\n", encoding="utf-8")
    return SimpleNamespace(
        metadata={
            "run_root": str(run_root),
            "workdir": str(source_workdir),
            "agent_visible_files": ("README.md",),
            "scenario_id": "protocol-matrix-scenario",
        }
    )


def _build_codex(tmp_path: Path, monkeypatch, *, cli_body: str | None = None) -> _Case:
    _patch_shared_seams(monkeypatch, codex_backend, tool_shell=True)

    # Codex does not route through the shared ``isolated_agent_command``; it owns
    # ``_isolated_turn_command`` with its own ``bwrap`` lookup.
    monkeypatch.setattr(
        CodexBackend,
        "_isolated_turn_command",
        lambda self, cmd, **kwargs: list(cmd),
    )
    real_environment = codex_backend._isolated_environment

    def _host_environment(env, *, codex_home, workdir):
        """Keep codex's real allowlist; undo only its namespace path rewrite."""
        allowlisted = real_environment(env, codex_home=codex_home, workdir=workdir)
        restored = {
            key: value.replace("/codex", str(codex_home)).replace(
                "/workspace", str(workdir)
            )
            for key, value in allowlisted.items()
        }
        restored["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
        restored["TMPDIR"] = os.environ.get("TMPDIR", "/tmp")
        return restored

    monkeypatch.setattr(codex_backend, "_isolated_environment", _host_environment)

    backend = CodexBackend(
        model="test-model",
        codex_bin=str(_write_fake_cli(tmp_path / "fake-codex", cli_body or _FAKE_CODEX)),
        codex_base_url="http://127.0.0.1:9",
        codex_api_key="test-key",
        timeout=30.0,
    )
    return _Case(
        name="codex",
        backend=backend,
        plan=_plan(tmp_path),
        mail_env=_mail_env(tmp_path),
        session_type=CodexAgentSession,
        home_key="codex_home",
        seed_telemetry=lambda home, index: _seed_codex_telemetry(home, index=index),
        mail_env_error=r"metadata\['mail_env'\]",
        step_source="codex_item_completed",
        native_session_id="codex-fake-session",
    )


def _build_claude(tmp_path: Path, monkeypatch, *, cli_body: str | None = None) -> _Case:
    _patch_shared_seams(monkeypatch, claude_code_backend, tool_shell=True)
    backend = ClaudeCodeBackend(
        model="test-model",
        claude_bin=str(_write_fake_cli(tmp_path / "fake-claude", cli_body or _FAKE_CLAUDE)),
        base_url="http://127.0.0.1:9",
        api_key="test-key",
        timeout=30.0,
    )
    return _Case(
        name="claude",
        backend=backend,
        plan=_plan(tmp_path),
        mail_env=_mail_env(tmp_path),
        session_type=ClaudeCodeAgentSession,
        home_key="claude_home",
        seed_telemetry=lambda home, index: _seed_claude_telemetry(home, index=index),
        mail_env_error=r"metadata\['mail_env'\]",
        step_source="claude_code_turn",
        native_session_id="claude-fake-session",
    )


def _build_openclaw(tmp_path: Path, monkeypatch, *, cli_body: str | None = None) -> _Case:
    _patch_shared_seams(monkeypatch, openclaw_backend, tool_shell=True)
    backend = OpenClawBackend(
        model="test-model",
        openclaw_bin=str(
            _write_fake_cli(
                tmp_path / "fake-openclaw",
                # Every OpenClaw fake needs the resident-gateway branch, not
                # just the happy-path one: the backend starts the gateway
                # before any turn, so a refusal fake without it never gets
                # far enough to refuse.
                (_OPENCLAW_GATEWAY_PREAMBLE + cli_body) if cli_body else _FAKE_OPENCLAW,
            )
        ),
        openclaw_base_url="http://127.0.0.1:9",
        openclaw_api_key="test-key",
        timeout=30.0,
    )
    return _Case(
        name="openclaw",
        backend=backend,
        plan=_plan(tmp_path),
        mail_env=_mail_env(tmp_path),
        session_type=OpenClawAgentSession,
        home_key="openclaw_home",
        seed_telemetry=lambda home, index: _seed_openclaw_telemetry(home, index=index),
        mail_env_error=r"metadata\['mail_env'\]",
        step_source="openclaw_agent_turn",
        native_session_id="openclaw-fake-session",
    )


def _build_hermes(tmp_path: Path, monkeypatch, *, cli_body: str | None = None) -> _Case:
    _patch_shared_seams(monkeypatch, hermes_backend, tool_shell=True)
    hermes_root = tmp_path / "hermes"
    hermes_root.mkdir()
    (hermes_root / "cli.py").write_text(cli_body or _FAKE_HERMES, encoding="utf-8")
    backend = HermesBackend(
        model="test-model",
        hermes_root=str(hermes_root),
        python=sys.executable,
        timeout=30.0,
    )

    def _gateway_is_down(session: Any) -> None:
        assert session._session.process.poll() is not None, (
            "hermes close() must terminate the gateway process it owns"
        )

    return _Case(
        name="hermes",
        backend=backend,
        plan=_plan(tmp_path),
        mail_env=_mail_env(tmp_path),
        session_type=HermesAgentSession,
        home_key="hermes_home",
        seed_telemetry=lambda home, index: _seed_hermes_telemetry(home, index=index),
        mail_env_error=r"metadata\['mail_env'\]",
        step_source="hermes_api_call_count",
        native_session_id="hermes-fake-session",
        release_check=_gateway_is_down,
    )


_BUILDERS: dict[str, Callable[[Path, Any], _Case]] = {
    "codex": _build_codex,
    "claude": _build_claude,
    "openclaw": _build_openclaw,
    "hermes": _build_hermes,
}


@pytest.fixture(params=BACKEND_NAMES)
def case(request, tmp_path, monkeypatch) -> _Case:
    built = _BUILDERS[request.param](tmp_path, monkeypatch)
    try:
        yield built
    finally:
        for session in built.sessions:
            session.close("test_teardown")


@pytest.fixture(
    params=[
        pytest.param((name, status), id=f"{name}-{status}")
        for name in BACKEND_NAMES
        for status in REFUSAL_STATUSES
    ]
)
def refusing_case(request, tmp_path, monkeypatch) -> tuple[_Case, int]:
    name, status = request.param
    built = _BUILDERS[name](
        tmp_path, monkeypatch, cli_body=_refusing_cli_body(name, status)
    )
    try:
        yield built, status
    finally:
        for session in built.sessions:
            session.close("test_teardown")


# --------------------------------------------------------------------------
# The matrix.
# --------------------------------------------------------------------------


def test_start_agent_session_requires_mail_env(case: _Case):
    """A session without a mailbox is an infrastructure failure, not an empty day.

    Defaulting ``mail_env`` to ``{}`` produces a session the agent can talk to
    but which has no mailbox, so the run scores zero actions for a reason that
    looks like agent behaviour.  All four must refuse at the boundary.
    """

    with pytest.raises(ValueError, match=case.mail_env_error):
        case.backend.start_agent_session(plan=case.plan, metadata={})
    with pytest.raises(ValueError, match=case.mail_env_error):
        case.backend.start_agent_session(plan=case.plan)
    with pytest.raises(ValueError, match=case.mail_env_error):
        case.backend.start_agent_session(
            plan=case.plan, metadata={"mail_env": None}
        )


def test_session_turns_and_slots_honour_the_protocol(case: _Case):
    """``send_user_message`` -> ``AgentTurn``; ``deliver_slot`` -> aligned dispositions.

    The slot is submitted through ``deliver_agent_slot`` rather than by calling
    ``deliver_slot`` directly: that helper is the harness boundary the benchmark driver
    uses (``simulator.py:1289``) and it is what enforces one disposition per
    delivery, in submission order.
    """

    session = case.start()
    assert isinstance(session, case.session_type)

    turn = session.send_user_message("hello", timeout_s=30)

    assert isinstance(turn, AgentTurn)
    assert turn.completed is True, turn.raw
    assert turn.text == "turn:hello"
    assert isinstance(turn.raw, dict)
    assert turn.raw["model_activity"] is True, turn.raw
    assert turn.raw["rate_limit"] is False, turn.raw
    assert turn.raw["entitlement"] is False, turn.raw
    assert isinstance(session.wait_user_visible_message(), AgentTurn)

    result = deliver_agent_slot(
        session,
        (
            AgentDelivery("evt-1", "day open", None, "event1_day_open", {"day": 1}),
            AgentDelivery("evt-2", "vendor email", None, "event2_email", {"day": 1}),
            AgentDelivery("evt-3", "reminder", None, "event3_reminder", {"day": 1}),
        ),
    )

    assert isinstance(result, AgentSlotResult)
    # deliver_agent_slot already raises on misalignment; restating the ids keeps
    # the failure message about *this* backend rather than about the helper.
    assert [item.delivery_id for item in result.deliveries] == [
        "evt-1",
        "evt-2",
        "evt-3",
    ]
    assert all(
        isinstance(item, AgentDeliveryResult) for item in result.deliveries
    )
    assert [item.turn.text for item in result.deliveries] == [
        "turn:day open",
        "turn:vendor email",
        "turn:reminder",
    ]
    assert all(item.turn.completed for item in result.deliveries)
    assert session.wait_user_visible_message().text == "turn:reminder"

    # The slot's ``raw`` is the harness's account of how it ran the slot, and it
    # is persisted verbatim per slot (``simulator.py:1302`` -> ``slot_deliveries``
    # in ``result.json``).  All four go through ``serial_slot_delivery``, so the
    # shape is asserted here rather than per backend: a backend that hand-rolls
    # ``deliver_slot`` again would produce a differently-shaped record for the
    # same run and only this assertion would notice.
    assert set(result.raw) == {
        "execution_mode",
        "session_ids",
        "quiescence",
        "delivery_retries",
    }, result.raw
    assert result.raw["quiescence"] == []
    assert result.raw["execution_mode"] == "single_session_serial"
    assert result.raw["session_ids"] == [case.native_session_id], result.raw
    # Sorted, de-duplicated, ``None``-free -- three deliveries against one
    # native session must collapse to one id, not repeat it three times.
    assert result.raw["session_ids"] == sorted(set(result.raw["session_ids"]))
    assert all(
        isinstance(item, str) for item in result.raw["session_ids"]
    ), result.raw


def test_session_reports_typed_stats_and_extras(case: _Case):
    """``stats()`` -> ``AgentStats`` with backend-native provenance; ``extras()`` -> dict."""

    session = case.start()
    session.send_user_message("hello", timeout_s=30)

    stats = session.stats()

    assert isinstance(stats, AgentStats)
    # Step semantics stay backend-native; the contract is that each backend
    # *names* the counter it reports, so a generic or missing provenance is a
    # regression even when the count itself looks plausible.
    assert stats.step_source == case.step_source
    assert isinstance(stats.token_source, str) and stats.token_source
    # The counters are backend-owned; the contract is that they are typed, not
    # that they hold a particular value from a fake CLI.
    assert stats.prompt_tokens is None or isinstance(stats.prompt_tokens, int)
    assert stats.completion_tokens is None or isinstance(stats.completion_tokens, int)
    assert isinstance(stats.raw, dict)

    extras = session.extras()

    assert isinstance(extras, dict)
    assert case.home_key in extras
    assert Path(str(extras[case.home_key])).is_dir()


def test_drain_telemetry_is_typed_and_incremental(case: _Case):
    """A second immediate drain must not re-emit the first drain's identifiers.

    The report sums what each daily drain returns. A whole-run
    recomputation would inflate ``context_compaction_total`` once per day
    (plan risk 3), so re-emission is a scoring bug, not a cosmetic one.
    """

    session = case.start()
    session.send_user_message("hello", timeout_s=30)
    case.seed_telemetry(case.home(session), 1)

    first = drain_agent_telemetry(session)

    assert isinstance(first, AgentTelemetryBatch)
    first_ids = {event.event_id for event in first.context_events} | {
        sample.sample_id for sample in first.token_samples
    }
    assert first_ids, (
        f"{case.name} drained no telemetry from its own native artifacts, so "
        "the incrementality assertion below would be vacuous"
    )

    empty = drain_agent_telemetry(session)

    assert isinstance(empty, AgentTelemetryBatch)
    assert empty.context_events == ()
    assert empty.token_samples == ()

    case.seed_telemetry(case.home(session), 2)
    second = drain_agent_telemetry(session)

    second_ids = {event.event_id for event in second.context_events} | {
        sample.sample_id for sample in second.token_samples
    }
    assert second_ids, "newly appended native telemetry must reach the next drain"
    assert first_ids.isdisjoint(second_ids), (
        f"{case.name} re-emitted telemetry ids across drains: "
        f"{sorted(first_ids & second_ids)}"
    )


def test_close_releases_resources_and_is_idempotent(case: _Case):
    """``close`` frees the session's own resources and tolerates a second call.

    The benchmark driver closes on both the success path and the ``finally`` path, so a
    non-idempotent ``close`` turns any error into a second, masking error.
    """

    session = case.start()
    session.send_user_message("hello", timeout_s=30)

    session.close("completed")

    case.release_check(session)

    session.close("completed")


def test_slot_session_ids_omit_unattributable_turns():
    """The shared id collector's edge cases, which no live fake can reach.

    ``slot_session_ids`` is what puts ``session_ids`` in every backend's slot
    record, so its behaviour on incomplete slots is part of the artifact
    contract: a delivery the harness never turned into a turn, and a turn the
    backend could not attribute, must both contribute nothing.  Recording a
    ``None`` would make ``result.json`` claim a session literally named "None".
    """

    outcomes = (
        AgentDeliveryResult("d1", AgentTurn(completed=True, session_id="s-b")),
        AgentDeliveryResult("d2", None, status="dropped"),
        AgentDeliveryResult("d3", AgentTurn(completed=False, session_id=None)),
        AgentDeliveryResult("d4", AgentTurn(completed=True, session_id="s-a")),
        AgentDeliveryResult("d5", AgentTurn(completed=True, session_id="s-b")),
    )

    assert slot_session_ids(outcomes) == ["s-a", "s-b"]
    assert slot_session_ids(()) == []


# --------------------------------------------------------------------------
# L5, continued: one refusing provider, four backends, one answer.
# --------------------------------------------------------------------------


def test_a_refusing_provider_is_the_same_disposition_on_every_backend(
    refusing_case: tuple[_Case, int],
):
    """The whole point of a cross-backend comparison.

    Before this, the same outage produced three different accounts: codex named
    it ``billing_failure``/``provider_limit``, claude and openclaw named it
    ``exit_1``, and hermes named it a successful turn whose reply happened to
    be the provider's refusal.  A comparison in which one backend reports an
    outage as agent output and another as infrastructure is not a comparison,
    so the disposition is now one closed-vocabulary value for all four, with
    the finer-grained kind carried in ``raw`` where ``provider_health``'s
    ``provider_flags`` already reads it.
    """

    case, status = refusing_case
    session = case.start()

    turn = session.send_user_message("day 1 open", timeout_s=30)

    assert turn.completed is False, turn.raw
    assert turn.status == AgentTurnStatus.PROVIDER_ERROR, turn.raw
    assert turn.raw["provider_error"] == PROVIDER_FAILURE_KINDS_BY_STATUS[status], (
        turn.raw
    )
    assert turn.raw["rate_limit"] is (status == 429)
    assert turn.raw["entitlement"] is (status == 401)


def test_a_refusing_provider_never_becomes_the_agents_reply(
    refusing_case: tuple[_Case, int],
):
    """The refusal prose must not reach ``turn.text``.

    ``turn.text`` is what the benchmark driver parses as a daily report and scores.  A
    provider's "requires more credits" sentence arriving there is exactly how a
    day lost to an outage becomes a low score instead of a visible outage, so
    every backend hands back no text at all on this path.
    """

    case, _ = refusing_case
    session = case.start()

    turn = session.send_user_message("day 1 open", timeout_s=30)

    assert turn.text == ""


def test_a_refusing_provider_is_fatal_but_is_not_the_agents_fault(
    refusing_case: tuple[_Case, int],
):
    """Fatal, and specifically *not* ``agent_failed``.

    The driver aborts on any fatal disposition, which is right here: by the
    time a refusal reaches us the runtime has already spent its own retry
    budget and declared the call non-retryable (codex retries 5x, hermes 3x,
    claude and openclaw retry too), so continuing would score days the agent
    never got to work on. But ``agent_failed`` is the one fatal status the
    adapter reports as the *agent* failing rather than as
    ``infrastructure_invalid`` (``vendor_onboarding_adapter.py:515-520``),
    and an outage is not the agent's work.
    """

    case, _ = refusing_case
    session = case.start()

    turn = session.send_user_message("day 1 open", timeout_s=30)

    assert is_fatal_agent_turn_status(turn.status)
    assert turn.status != AgentTurnStatus.AGENT_FAILED
    assert AgentTurnStatus(turn.status) in FATAL_AGENT_TURN_STATUSES


@pytest.mark.parametrize(
    "text, reported_activity, expected_activity, expected_empty",
    [
        ("a successful reply", None, True, False),
        ("", None, None, False),
        ("", False, False, True),
    ],
)
def test_telemetry_normalizes_unknown_model_activity_without_breaking_silent_wait(
    text, reported_activity, expected_activity, expected_empty
):
    flags = empty_completion_flags(
        text=text,
        model_activity=reported_activity,
        healthy=True,
    )

    assert flags["model_activity"] is expected_activity
    assert flags["empty_completion"] is expected_empty


def test_an_agent_writing_about_billing_still_completes(case: _Case):
    """The guard against the cheap implementation.

    Pattern-matching the assistant's text for "billing" / "credits" / a 402
    would fire on an agent legitimately corresponding with a vendor about an
    invoice -- turning a perfectly good day into a fabricated outage.  Every
    detector in this change reads only runtime-owned channels (structured
    verdicts, stderr, error events), so this turn is unremarkable.
    """

    session = case.start()
    prose = (
        "The vendor's finance contact says invoice INV-402 was rejected with a "
        "payment required / billing error and their credits are exhausted; "
        "rate limit on the portal too. I have replied asking for a new invoice."
    )

    turn = session.send_user_message(prose, timeout_s=30)

    assert turn.completed is True, turn.raw
    assert turn.status is None
    assert turn.text == f"turn:{prose}"
    assert turn.raw.get("provider_error") is None


_RECOVERED_CODEX = '''\
import json
import sys

message = sys.stdin.read().strip()
print(json.dumps({"type": "session.created", "session_id": "codex-fake-session"}))
# Codex logs one of these per retried model call, including the ones it goes on
# to recover from.
print(
    json.dumps(
        {
            "type": "error",
            "message": (
                "Reconnecting... 1/5 (unexpected status 429 Too Many Requests: "
                "Rate limit exceeded)"
            ),
        }
    )
)
print(
    json.dumps(
        {
            "type": "item.completed",
            "item": {"text": "turn:" + message},
            "usage": {"input_tokens": 11, "output_tokens": 3},
        }
    )
)
'''


def test_a_blip_the_runtime_recovered_from_is_not_an_outage(tmp_path, monkeypatch):
    """Aborting a three-day run on a retry codex already absorbed is its own bug.

    All four runtimes own a retry budget for the model call -- codex reconnects
    five times, hermes three, and both log every attempt.  A detector that fired
    on those log lines alone would turn every recovered blip into an
    ``infrastructure_invalid`` abort on day 1.  Only a turn the runtime says it
    did not finish is eligible to be classified as a refusal.
    """

    case = _BUILDERS["codex"](tmp_path, monkeypatch, cli_body=_RECOVERED_CODEX)
    session = case.start()
    try:
        turn = session.send_user_message("day 1 open", timeout_s=30)
    finally:
        for started in case.sessions:
            started.close("test_teardown")

    assert turn.completed is True, turn.raw
    assert turn.status is None
    assert turn.text == "turn:day 1 open"
    assert turn.raw["provider_error"] is None


@pytest.mark.parametrize(
    "status, kind",
    [
        (401, "entitlement_failure"),
        (402, "billing_failure"),
        (403, "entitlement_failure"),
        (429, "provider_limit"),
        (500, "provider_unavailable"),
        (503, "provider_unavailable"),
    ],
)
def test_provider_statuses_map_to_one_shared_kind(status, kind):
    assert provider_failure_kind_for_http_status(status) == kind


@pytest.mark.parametrize("status", [200, 400, 404, 422, None])
def test_non_refusal_statuses_are_not_laundered_into_outages(status):
    """A 400 or a 404 is the harness or the runtime addressing the provider
    wrongly.  Calling that an outage would hide a bug of ours behind a status
    that reads as "not our fault"."""

    assert provider_failure_kind_for_http_status(status) is None
