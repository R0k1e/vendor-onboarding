"""Session-protocol tests for the Hermes gateway backend.

``baselines/hermes-agent`` is not available on every host, so these tests drive a
fake ``cli.py`` that exposes the same contract the real gateway does: an
OpenAI-compatible API server on ``API_SERVER_HOST``/``API_SERVER_PORT`` guarded by
``API_SERVER_KEY``.  ``HERMES_FAKE_MODE`` selects the failure the fake reproduces.

Filesystem isolation itself is covered by ``test_agent_filesystem_isolation.py``
and needs bubblewrap; the three isolation seams are stubbed here so the session
semantics can be tested on any host.
"""

from __future__ import annotations

import json
import socket
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_framework.agent_session import (
    AgentDelivery,
    AgentTelemetryBatch,
    AgentTurnStatus,
    deliver_agent_slot,
    drain_agent_telemetry,
    is_fatal_agent_turn_status,
)
from eval_framework.backends import hermes_backend
from eval_framework.backends.hermes_backend import (
    HermesAgentSession,
    HermesBackend,
    HermesGatewayUnavailable,
    _hermes_compression_rows,
    _hermes_logged_credential_failure,
    _hermes_wrapped_credential_failure,
)


_FAKE_HERMES_SESSION_ID = "hermes-fake-session"


def test_codex_credential_failure_is_detected_from_gateway_log():
    assert _hermes_logged_credential_failure(
        "inference_gateway.upstream.error CredentialError: "
        "no Codex credential configured"
    )


def test_codex_credential_failure_wrapped_as_assistant_choice_is_detected():
    assert _hermes_wrapped_credential_failure(
        "API call failed after 3 retries: HTTP 500: CredentialError: "
        "no Codex credential configured"
    )
    assert not _hermes_wrapped_credential_failure(
        "I found a CredentialError while reviewing the logs."
    )

_FAKE_CLI = '''\
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = os.environ.get("HERMES_FAKE_MODE", "ok")
HOST = os.environ["API_SERVER_HOST"]
PORT = int(os.environ["API_SERVER_PORT"])
KEY = os.environ["API_SERVER_KEY"]

if MODE == "never_bind":
    print("fake hermes gateway starting", flush=True)
    time.sleep(300)
    raise SystemExit(0)

if MODE == "slow_start":
    time.sleep(1.0)


SESSION_ID = "hermes-fake-session"
# Every turn a caller makes appends its X-Hermes-Session-Id (empty when absent).
CONTINUATIONS = []
_COMPLETIONS = [0]


def _completion_id():
    _COMPLETIONS[0] += 1
    return "chatcmpl-%08d" % _COMPLETIONS[0]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        return

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        # The real gateway reports the session only here -- never in the body.
        # `id` above is the per-response completion id and is deliberately
        # different every time, exactly as api_server.py emits it.
        self.send_header("X-Hermes-Session-Id", SESSION_ID)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        # The fake runs as a subprocess, so what it observed is only reachable
        # over the wire.  This route exists for the tests, not for hermes.
        if self.path == "/debug/continuations":
            self._json(200, {"continuations": CONTINUATIONS})
            return
        self._json(404, {"error": "unknown route"})

    # Reproduces, byte for byte, what baselines/hermes-agent answers when the
    # model provider behind it refuses -- captured by driving the real gateway
    # against a stub provider that returns the status (see the module docstring).
    # The two things that matter: the HTTP status is 200, and the refusal prose
    # is in `message.content`.  The only machine-readable dissent is the
    # top-level `hermes` block and `finish_reason`.
    PROVIDER_REFUSALS = {
        "provider_402": (
            "Billing or credits exhausted: HTTP 402: This request requires more "
            "credits, or fewer max_tokens. You requested up to 32000 tokens, but "
            "can only afford 0.\\n\\nOpenai Api reported that billing, credits, or "
            "account entitlement is exhausted for openai/gpt-5.5.",
            "HTTP 402: This request requires more credits, or fewer max_tokens. "
            "You requested up to 32000 tokens, but can only afford 0.",
            "ERROR agent.conversation_loop: Non-retryable client error: Error "
            "code: 402 - {'error': {'message': 'This request requires more "
            "credits...', 'code': 402}}",
        ),
        "provider_429": (
            "API call failed after 3 retries: HTTP 429: Rate limit exceeded: "
            "free-models-per-day",
            "HTTP 429: Rate limit exceeded: free-models-per-day",
            "ERROR agent.conversation_loop: API call failed after 3 retries. "
            "HTTP 429: Rate limit exceeded: free-models-per-day | "
            "provider=openai-api model=openai/gpt-5.5",
        ),
        "provider_500": (
            "HTTP 500: Internal Server Error",
            "HTTP 500: Internal Server Error",
            "ERROR agent.conversation_loop: Non-retryable client error: Error "
            "code: 500 - {'error': {'message': 'Internal Server Error'}}",
        ),
        # The gateway named the failure only in its log, not in the verdict
        # block's summary.  The turn must still be a provider error.
        "provider_log_only": (
            "The provider did not answer.",
            "agent run aborted",
            "WARNING agent.conversation_loop: API call failed (attempt 1/3) "
            "error_type=APIStatusError provider=openai-api "
            "base_url=https://provider.example.invalid/v1 model=gpt-5.6-terra "
            "summary=HTTP 402: This request requires more credits",
        ),
        # No assistant text at all: the gateway takes its 502 hard-fail path and
        # carries the same verdict block inside an OpenAI error envelope.
        "provider_502": (
            "",
            "HTTP 402: This request requires more credits",
            "ERROR agent.conversation_loop: Non-retryable client error: Error "
            "code: 402 - {'error': {'message': 'more credits', 'code': 402}}",
        ),
    }

    def _provider_refusal(self):
        content, summary, log_line = self.PROVIDER_REFUSALS[MODE]
        # The real gateway writes these while it retries, i.e. seconds before it
        # answers.  Writing them first keeps the fake honest about that order.
        sys.stderr.write(log_line + "\\n")
        sys.stderr.flush()
        time.sleep(0.3)
        block = {
            "completed": False,
            "partial": False,
            "failed": True,
            "error": summary,
            "error_code": "agent_error",
        }
        if not content:
            self._json(
                502,
                {
                    "error": {
                        "message": summary,
                        "type": "server_error",
                        "code": "agent_incomplete",
                        "hermes": {k: block[k] for k in ("completed", "partial", "failed")},
                    }
                },
            )
            return
        self._json(
            200,
            {
                "id": _completion_id(),
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "error",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "hermes": block,
            },
        )

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        if self.headers.get("Authorization") != "Bearer " + KEY:
            self._json(401, {"error": "unauthorized"})
            return
        # Record the continuation header per turn so a test can assert the
        # backend carries the session forward rather than starting fresh.
        CONTINUATIONS.append(self.headers.get("X-Hermes-Session-Id") or "")
        if MODE == "refuse_post":
            self.close_connection = True
            return
        if MODE == "http_error":
            self._json(503, {"error": "provider unavailable"})
            return
        if MODE.startswith("provider_"):
            self._provider_refusal()
            return
        if MODE == "agent_failed_verdict":
            # The gateway failed the turn for a reason of its own: the verdict
            # block is present, but nothing anywhere says a model call failed.
            self._json(
                200,
                {
                    "id": _completion_id(),
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Agent run did not produce a response.",
                            },
                            "finish_reason": "error",
                        }
                    ],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                    "hermes": {
                        "completed": False,
                        "partial": False,
                        "failed": True,
                        "error": "tool registry failed to initialise",
                        "error_code": "agent_error",
                    },
                },
            )
            return
        if MODE == "iteration_budget_spent":
            # The agent worked a busy day and used its whole iteration budget.
            # `completed` is false and the verdict block is present, but the
            # gateway chose `finish_reason: "stop"` and reported no error --
            # this is a real answer.
            self._json(
                200,
                {
                    "id": _completion_id(),
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "turn:the full daily report",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
                    "hermes": {
                        "completed": False,
                        "partial": False,
                        "failed": False,
                        "error": None,
                        "error_code": "agent_error",
                    },
                },
            )
            return
        if MODE == "truncated":
            # `output_truncated` is real agent output that ran out of room.  It
            # is not a refusal and must keep being scored as a reply.
            self._json(
                200,
                {
                    "id": _completion_id(),
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "turn:partial answer",
                            },
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
                    "hermes": {
                        "completed": False,
                        "partial": True,
                        "failed": False,
                        "error": "output truncated",
                        "error_code": "output_truncated",
                    },
                },
            )
            return
        if MODE == "stream_empty":
            # Simulate Hermes returning an HTTP 200 with no choices after its
            # provider stream died.  The stderr marker is the signal the real
            # backend uses to distinguish this from a valid silent wait.
            sys.stderr.write(
                "WARNING agent.chat_completion_helpers: Streaming failed after "
                "partial delivery: peer closed connection without sending "
                "complete message body (incomplete chunked read)\\n"
            )
            sys.stderr.flush()
            self._json(
                200,
                {
                    "id": _completion_id(),
                    "object": "chat.completion",
                    "choices": [],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 0},
                },
            )
            return
        if MODE == "slow_turn":
            time.sleep(30)
        if MODE == "lazy_turn":
            time.sleep(2.0)
        request = json.loads(raw.decode() or "{}")
        content = request["messages"][-1]["content"]
        if MODE == "recovered_blip":
            # Hermes retried the model call, logged the attempt, and then
            # succeeded.  The completion carries no verdict block.
            sys.stderr.write(
                "WARNING agent.conversation_loop: API call failed (attempt 1/3) "
                "error_type=RateLimitError provider=openai-api "
                "summary=HTTP 429: Rate limit exceeded\\n"
            )
            sys.stderr.flush()
            time.sleep(0.3)
        if MODE == "silent":
            content = ""
        else:
            content = "turn:" + content
        self._json(
            200,
            {
                "id": _completion_id(),
                "object": "chat.completion",
                "model": request.get("model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "prompt_tokens_details": {"cached_tokens": 7},
                    "cache_read_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 14,
                    "inference_call_count": 4,
                },
            },
        )


server = ThreadingHTTPServer((HOST, PORT), Handler)
print("fake hermes gateway ready", flush=True)
server.serve_forever()
'''


_MAIL_ENV = {
    "EMAIL_ADDRESS": "procurement@meridian-supply.com",
    "EMAIL_PASSWORD": "mailbox-password",
    "EMAIL_IMAP_HOST": "127.0.0.1",
    "EMAIL_IMAP_PORT": "1993",
    "EMAIL_SMTP_HOST": "127.0.0.1",
    "EMAIL_SMTP_PORT": "1587",
}


class _FakeMailProxy:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Harness:
    """One fake-CLI hermes backend plus the plan and stubs it needs."""

    def __init__(self, *, backend: HermesBackend, plan, mail_proxy: _FakeMailProxy):
        self.backend = backend
        self.plan = plan
        self.mail_proxy = mail_proxy
        self.sessions: list[HermesAgentSession] = []

    def start(self, **kwargs) -> HermesAgentSession:
        session = HermesAgentSession(
            self.backend.start_vendor_onboarding_session(
                self.plan, mail_env=dict(_MAIL_ENV), **kwargs
            )
        )
        self.sessions.append(session)
        return session


@pytest.fixture
def harness(tmp_path, monkeypatch):
    hermes_root = tmp_path / "hermes"
    hermes_root.mkdir()
    (hermes_root / "cli.py").write_text(_FAKE_CLI, encoding="utf-8")

    run_root = tmp_path / "run"
    run_root.mkdir()
    source_workdir = tmp_path / "source"
    source_workdir.mkdir()
    (source_workdir / "README.md").write_text("public\n", encoding="utf-8")
    ca_cert = tmp_path / "mail-ca.pem"
    ca_cert.write_text("test-ca\n", encoding="utf-8")
    monkeypatch.setitem(_MAIL_ENV, "SSL_CERT_FILE", str(ca_cert))

    def _stub_tool_shell(
        *, workdir: Path, env, executable_name="bash", agent_workdir=None, **_kwargs
    ):
        shell_dir = Path(workdir) / ".agent" / "shell"
        shell_dir.mkdir(parents=True, exist_ok=True)
        shell_path = shell_dir / executable_name
        shell_path.write_text("#!/bin/sh\nexec /bin/sh \"$@\"\n", encoding="utf-8")
        shell_path.chmod(0o755)
        return shell_path

    mail_proxy = _FakeMailProxy()
    monkeypatch.setattr(
        hermes_backend, "isolated_agent_command", lambda command, **kwargs: list(command)
    )
    monkeypatch.setattr(hermes_backend, "install_agent_tool_shell", _stub_tool_shell)

    backend = HermesBackend(
        model="test-model",
        hermes_root=str(hermes_root),
        python=sys.executable,
        timeout=30.0,
    )
    plan = SimpleNamespace(
        metadata={
            "run_root": str(run_root),
            "workdir": str(source_workdir),
            "agent_visible_files": ("README.md",),
            "scenario_id": "hermes-session-scenario",
        }
    )
    harness = _Harness(backend=backend, plan=plan, mail_proxy=mail_proxy)
    try:
        yield harness
    finally:
        for session in harness.sessions:
            session.close("test_teardown")


def _mode(monkeypatch, value: str) -> None:
    monkeypatch.setenv("HERMES_FAKE_MODE", value)


def test_start_agent_session_requires_mail_env(harness):
    with pytest.raises(ValueError, match=r"metadata\['mail_env'\]"):
        harness.backend.start_agent_session(plan=harness.plan)
    with pytest.raises(ValueError, match=r"metadata\['mail_env'\]"):
        harness.backend.start_agent_session(plan=harness.plan, metadata={"mail_env": None})


def test_memory_defaults_are_not_overridden(harness):
    session = harness.start(readiness_timeout_s=30)
    config = json.loads((session.hermes_home / "config.yaml").read_text())

    assert "memory" not in config


def test_readiness_poll_waits_for_the_api_server_to_bind(harness, monkeypatch):
    _mode(monkeypatch, "slow_start")

    started = time.monotonic()
    session = harness.start(readiness_timeout_s=30)
    elapsed = time.monotonic() - started

    assert session._session.readiness["ready"] is True
    assert session._session.readiness["attempts"] >= 2
    assert elapsed >= 1.0
    turn = session.send_user_message("probe", timeout_s=20)
    assert turn.completed is True
    assert turn.text == "turn:probe"
    assert turn.status is None


def test_readiness_failure_is_reported_and_releases_the_process(harness, monkeypatch):
    _mode(monkeypatch, "never_bind")

    with pytest.raises(HermesGatewayUnavailable) as excinfo:
        harness.start(readiness_timeout_s=1.5)

    assert "infrastructure_invalid" in str(excinfo.value)
    assert harness.backend.hermes_root.is_dir()


def test_agent_session_maps_one_delivery_to_one_turn(harness, monkeypatch):
    _mode(monkeypatch, "ok")
    session = harness.start(readiness_timeout_s=30)

    result = deliver_agent_slot(
        session,
        (
            AgentDelivery("evt-1", "day open", None, "event1_day_open", {"day": 1}),
            AgentDelivery("evt-2", "vendor email", None, "event2_email", {"day": 1}),
        ),
    )

    assert [item.delivery_id for item in result.deliveries] == ["evt-1", "evt-2"]
    assert result.raw["execution_mode"] == "single_session_serial"
    assert [item.turn.text for item in result.deliveries] == [
        "turn:day open",
        "turn:vendor email",
    ]
    assert all(item.turn.completed for item in result.deliveries)
    assert session.session_id == "hermes-fake-session"
    assert session.wait_user_visible_message().text == "turn:vendor email"
    extras = session.extras()
    assert extras["hermes_session_id"] == "hermes-fake-session"
    assert extras["api_base_url"].startswith("http://127.0.0.1:")
    assert Path(extras["hermes_home"]).is_dir()
    stats = session.stats()
    assert stats.step_source == "hermes_api_call_count"
    assert stats.token_source == "hermes_agent_log_api_call"


def test_turns_continue_one_hermes_session_instead_of_starting_fresh(
    harness, monkeypatch
):
    """Every turn after the first must carry ``X-Hermes-Session-Id``.

    ``/v1/chat/completions`` is stateless unless the caller opts in, and this
    backend sends one message per turn rather than the whole transcript. Without
    the header Hermes derives a different session for every turn and loses its
    prior work. This test enforces the shared ``single_session_serial`` contract.
    """
    _mode(monkeypatch, "ok")
    session = harness.start(readiness_timeout_s=30)

    session.send_user_message("day 1 open", timeout_s=20)
    session.send_user_message("vendor email", timeout_s=20)
    session.send_user_message("write the daily report", timeout_s=20)

    base_url = session.extras()["api_base_url"]
    with urllib.request.urlopen(f"{base_url}/debug/continuations", timeout=20) as reply:
        seen = json.loads(reply.read().decode())["continuations"]

    # The first turn has no session to continue; every later one continues the
    # session the gateway reported in its response header.
    assert seen[0] == ""
    assert seen[1:] == ["hermes-fake-session"] * (len(seen) - 1)
    assert len(seen) == 3
    # And the session must be the gateway's session, never the per-response
    # completion id -- reading `id` out of the body was the original defect.
    assert session.session_id == "hermes-fake-session"


def test_evaluator_restart_resumes_persisted_hermes_session(harness, monkeypatch):
    """A new evaluator process must look continuous to Hermes and the agent."""

    _mode(monkeypatch, "ok")
    first = harness.start(readiness_timeout_s=30)
    first.send_user_message("before restart", timeout_s=20)
    assert first.session_id == _FAKE_HERMES_SESSION_ID
    first.close("controlled_restart")

    resumed = harness.start(readiness_timeout_s=30)
    resumed.send_user_message("after restart", timeout_s=20)
    base_url = resumed.extras()["api_base_url"]
    with urllib.request.urlopen(f"{base_url}/debug/continuations", timeout=20) as reply:
        seen = json.loads(reply.read().decode())["continuations"]

    # The first turn issued by the replacement gateway already carries the
    # durable native session id; it must not create a fresh conversation.
    assert seen[-1] == _FAKE_HERMES_SESSION_ID
    assert resumed.session_id == _FAKE_HERMES_SESSION_ID


def test_gateway_that_answers_with_no_text_is_a_silent_wait(harness, monkeypatch):
    _mode(monkeypatch, "silent")
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("stay quiet", timeout_s=20)

    assert turn.completed is True
    assert turn.text == ""
    assert turn.status == AgentTurnStatus.SILENT_WAIT


@pytest.mark.parametrize("mode", ["refuse_post", "http_error"])
def test_non_answering_endpoint_yields_transport_error(harness, monkeypatch, mode):
    _mode(monkeypatch, mode)
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("probe", timeout_s=20)

    assert turn.completed is False
    assert turn.status == AgentTurnStatus.TRANSPORT_ERROR
    assert turn.text == ""
    assert turn.raw["error"]


def test_exceeded_turn_timeout_yields_timeout(harness, monkeypatch):
    _mode(monkeypatch, "slow_turn")
    session = harness.start(readiness_timeout_s=30)

    started = time.monotonic()
    turn = session.send_user_message("probe", timeout_s=1)
    elapsed = time.monotonic() - started

    assert turn.completed is False
    assert turn.status == AgentTurnStatus.TIMEOUT
    assert turn.raw["retryable"] is True
    assert turn.raw["timeout_recovery"]["restarted"] is True
    assert elapsed < 20


def test_partial_stream_failure_is_retryable_and_does_not_become_silent_wait(
    harness, monkeypatch
):
    _mode(monkeypatch, "stream_empty")
    session = harness.start(readiness_timeout_s=30)

    result = deliver_agent_slot(
        session,
        (AgentDelivery("evt-stream", "vendor email", None, "event2_email", {"day": 1}),),
    )

    delivery = result.deliveries[0]
    assert delivery.turn is not None
    assert delivery.turn.status == AgentTurnStatus.PROVIDER_ERROR
    assert delivery.turn.text == ""
    attempts = delivery.raw["delivery_retry"]
    assert len(attempts) == 3
    assert all(item["retryable"] is True for item in attempts)
    assert all(
        item["retry_reason"] == "hermes_upstream_stream_incomplete"
        for item in attempts
    )


def test_default_timeout_uses_the_native_unbounded_turn(harness, monkeypatch):
    """Hermes does not receive a benchmark-imposed per-turn deadline."""
    _mode(monkeypatch, "lazy_turn")
    backend = HermesBackend(
        model="test-model",
        hermes_root=str(harness.backend.hermes_root),
        python=sys.executable,
    )
    assert backend.timeout == 0.0

    harness.backend = backend
    session = harness.start(readiness_timeout_s=30)
    hermes_session = session._session
    # The delivery carries no timeout_s, so the backend default is what applies.
    assert hermes_session._request_timeout(None) is None

    started = time.monotonic()
    result = deliver_agent_slot(
        session,
        (AgentDelivery("evt-1", "slow vendor reply", None, "event2_email", {"day": 1}),),
    )
    elapsed = time.monotonic() - started

    turn = result.deliveries[0].turn
    assert turn.completed is True
    assert turn.status is None
    assert turn.text == "turn:slow vendor reply"
    assert turn.raw["request_timeout_s"] is None
    assert elapsed >= 2.0


def test_dead_gateway_is_reported_as_agent_failed(harness, monkeypatch):
    _mode(monkeypatch, "ok")
    session = harness.start(readiness_timeout_s=30)
    session._session.process.terminate()

    turn = session.send_user_message("probe", timeout_s=5)

    assert turn.completed is False
    assert turn.status == AgentTurnStatus.AGENT_FAILED


@pytest.mark.parametrize(
    "mode, kind",
    [
        ("provider_402", "billing_failure"),
        ("provider_429", "provider_limit"),
        ("provider_500", "provider_unavailable"),
        ("provider_log_only", "billing_failure"),
        ("provider_502", "billing_failure"),
    ],
)
def test_provider_refusal_is_not_a_reply(harness, monkeypatch, mode, kind):
    """Treat a provider refusal in an HTTP 200 body as an outage."""

    _mode(monkeypatch, mode)
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("day 1 open", timeout_s=20)

    assert turn.completed is False
    assert turn.status == AgentTurnStatus.PROVIDER_ERROR
    assert is_fatal_agent_turn_status(turn.status)
    assert turn.raw["provider_error"] == kind
    assert turn.raw["rate_limit"] is (kind == "provider_limit")
    assert turn.raw["entitlement"] is (kind == "entitlement_failure")
    # The refusal prose must not survive as agent output anywhere the scorer
    # can reach it: `turn.text` is what the report parser reads.
    assert turn.text == ""
    assert "credits" not in turn.text


def test_provider_refusal_keeps_the_evidence_out_of_band(harness, monkeypatch):
    """The prose is preserved for diagnosis -- in ``raw``, never as the reply."""

    _mode(monkeypatch, "provider_402")
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("day 1 open", timeout_s=20)

    assert "402" in turn.raw["error"]
    assert turn.raw["hermes_verdict"]["failed"] is True
    assert turn.raw["hermes_verdict"]["finish_reason"] == "error"
    assert "Billing or credits exhausted" in turn.raw["response_text"]
    assert "agent.conversation_loop" in turn.raw["gateway_log"]


def test_gateway_failure_without_a_model_call_stays_agent_failed(harness, monkeypatch):
    """Not every incomplete turn is an outage.

    The gateway can fail a turn for reasons of its own.  Reporting that as
    ``provider_error`` would blame infrastructure for something that is not
    infrastructure, so it keeps the disposition it already had.
    """

    _mode(monkeypatch, "agent_failed_verdict")
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("day 1 open", timeout_s=20)

    assert turn.completed is False
    assert turn.status == AgentTurnStatus.AGENT_FAILED
    assert turn.raw.get("provider_error") is None
    assert turn.text == ""


def test_truncated_output_is_still_the_agent_replying(harness, monkeypatch):
    """``output_truncated`` is agent work that ran out of room, not a refusal.

    The verdict block is present for truncation too, so a rule that keyed only
    on "block present" would abort a run every time an agent wrote a long
    report.  Only ``failed`` and an unexplained ``completed: false`` count.
    """

    _mode(monkeypatch, "truncated")
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("write the report", timeout_s=20)

    assert turn.completed is True
    assert turn.text == "turn:partial answer"
    assert turn.status is None


def test_a_spent_iteration_budget_is_still_the_agent_replying(harness, monkeypatch):
    """``completed: false`` alone is not a failure.

    ``finalize_turn`` reports ``completed: false`` for any turn that used its
    whole iteration budget without ending on a plain text response -- a busy
    day, not a broken one -- and the gateway then emits the verdict block while
    still choosing ``finish_reason: "stop"``.  Keying on the block's presence
    would abort the run on exactly the days the agent worked hardest.
    """

    _mode(monkeypatch, "iteration_budget_spent")
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("day 1 open", timeout_s=20)

    assert turn.completed is True
    assert turn.status is None
    assert turn.text == "turn:the full daily report"


def test_a_retry_hermes_recovered_from_is_not_an_outage(harness, monkeypatch):
    """The gateway logs every failed attempt, including ones it recovers from.

    Hermes gives a model call three attempts and logs each one.  If the log
    line alone were the signal, a transient 429 that hermes absorbed would
    abort a three-day run on day 1 -- so the log is only ever consulted *after*
    the gateway's verdict block has already said the turn did not complete, and
    a recovered turn carries no verdict block at all.
    """

    _mode(monkeypatch, "recovered_blip")
    session = harness.start(readiness_timeout_s=30)

    turn = session.send_user_message("day 1 open", timeout_s=20)

    assert turn.completed is True
    assert turn.status is None
    assert turn.text == "turn:day 1 open"
    assert "agent.conversation_loop" in session._session.process.stderr_text()


def _write_agent_log(hermes_home: Path, lines: list[str]) -> None:
    log_path = hermes_home / "logs" / "agent.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        for line in lines:
            stream.write(line + "\n")


def test_compression_lineage_counts_each_child_session(tmp_path):
    db = tmp_path / "state.db"
    connection = sqlite3.connect(db)
    connection.execute(
        """CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            source TEXT,
            parent_session_id TEXT,
            started_at REAL,
            ended_at REAL,
            end_reason TEXT
        )"""
    )
    connection.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
        ("parent", "api_server", None, 1.0, 40.0, "compression"),
    )
    for index, started_at in enumerate((10.0, 20.0, 30.0, 40.0), start=1):
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
            (f"child-{index}", "api_server", "parent", started_at, None, None),
        )
    # Delegated children share parent_session_id but are not compression
    # continuation sessions and therefore have a different source.
    connection.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
        ("delegate", "delegate", "parent", 25.0, None, None),
    )
    connection.commit()
    connection.close()

    rows = _hermes_compression_rows(db, "parent")

    assert [row["child_session_id"] for row in rows] == [
        "child-1",
        "child-2",
        "child-3",
        "child-4",
    ]
    assert [row["observed_at"] for row in rows] == [
        "1970-01-01T00:00:10+00:00",
        "1970-01-01T00:00:20+00:00",
        "1970-01-01T00:00:30+00:00",
        "1970-01-01T00:00:40+00:00",
    ]


def test_drain_telemetry_is_incremental(harness, monkeypatch):
    _mode(monkeypatch, "ok")
    session = harness.start(readiness_timeout_s=30)
    hermes_home = session.hermes_home
    sqlite3.connect(hermes_home / "state.db").close()
    _write_agent_log(
        hermes_home,
        [
            "2026-08-07 09:00:00.000 API call #1: model=test in=100 out=10",
            "2026-08-07 09:01:00.000 context compression started: session=s1 tokens=~120,000",
            "2026-08-07 09:01:30.000 context compression done: session=s1 tokens=~30,000",
            "2026-08-07 09:02:00.000 API call #2: model=test in=200 out=20",
        ],
    )

    first = drain_agent_telemetry(session)

    assert isinstance(first, AgentTelemetryBatch)
    assert len(first.context_events) == 1
    assert len(first.token_samples) == 2
    assert first.context_events[0].tokens_before == 120000
    assert first.context_events[0].tokens_after == 30000

    empty = drain_agent_telemetry(session)

    assert empty.context_events == ()
    assert empty.token_samples == ()

    _write_agent_log(
        hermes_home,
        [
            "2026-08-07 09:03:00.000 API call #3: model=test in=300 out=30",
            "2026-08-07 09:04:00.000 context compression started: session=s2 tokens=~150,000",
            "2026-08-07 09:04:30.000 context compression done: session=s2 tokens=~40,000",
        ],
    )

    second = drain_agent_telemetry(session)

    assert len(second.context_events) == 1
    assert second.context_events[0].session_id == "s2"
    assert len(second.token_samples) == 1
    assert second.token_samples[0].input_tokens == 300
    # Cumulative totals stay whole-run even though the batch is incremental.
    assert second.token_samples[0].cumulative_input_tokens == 600
    first_ids = {event.event_id for event in first.context_events}
    assert first_ids.isdisjoint({event.event_id for event in second.context_events})


def test_hermes_response_usage_is_emitted_as_token_telemetry(harness, monkeypatch):
    _mode(monkeypatch, "ok")
    session = harness.start(readiness_timeout_s=30)

    session.send_user_message("day 1 open", timeout_s=20)
    first = drain_agent_telemetry(session)

    assert len(first.token_samples) == 1
    sample = first.token_samples[0]
    assert sample.input_tokens == 11
    assert sample.cached_input_tokens == 7
    assert sample.output_tokens == 3
    assert sample.inference_call_count == 4
    assert sample.granularity == "agent_turn_aggregate"
    assert sample.cumulative_input_tokens == 11
    assert sample.cumulative_cached_input_tokens == 7
    assert sample.token_measurement == "provider_reported_components"

    assert drain_agent_telemetry(session).token_samples == ()


def test_hermes_log_cache_usage_is_preserved(harness, monkeypatch):
    _mode(monkeypatch, "ok")
    session = harness.start(readiness_timeout_s=30)
    _write_agent_log(
        session.hermes_home,
        [
            "2026-08-07 09:00:00.000 API call #1: model=test in=100 out=10 cache=80/100",
            "2026-08-07 09:01:00.000 API call #2: model=test in=200 out=20",
        ],
    )

    batch = drain_agent_telemetry(session)

    assert batch.token_samples[0].cached_input_tokens == 80
    assert batch.token_samples[0].cumulative_cached_input_tokens == 80
    assert batch.token_samples[0].token_measurement == "provider_reported_components"
    assert batch.token_samples[1].cached_input_tokens is None


def test_close_terminates_the_gateway(harness, monkeypatch):
    _mode(monkeypatch, "ok")
    session = harness.start(readiness_timeout_s=30)
    process = session._session.process
    assert process.poll() is None

    session.close("completed")

    assert process.poll() is not None
    # Idempotent: the simulator closes on both the success and the finally path.
    session.close("completed")
    turn = session.send_user_message("after close", timeout_s=5)
    assert turn.status == AgentTurnStatus.TRANSPORT_ERROR


def test_v1_gateway_entry_point_survives_the_session_split(harness, monkeypatch):
    """``run_vendor_onboarding_gateway`` still owns one bounded process.

    The v1 adapter and the isolation test both call it; splitting setup out into
    ``_prepare_gateway`` must not change what it observably does.
    """
    _mode(monkeypatch, "ok")
    seen: dict[str, object] = {}

    def after_start(api_info: dict) -> None:
        seen["api_info"] = dict(api_info)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(
                    (api_info["host"], int(api_info["port"])), timeout=1.0
                ):
                    break
            except OSError:
                time.sleep(0.1)
        request = urllib.request.Request(
            f"{api_info['base_url']}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "gateway turn"}],
                    "stream": False,
                }
            ).encode(),
            headers={
                "Authorization": f"Bearer {api_info['key']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as reply:
            seen["text"] = json.loads(reply.read().decode())["choices"][0]["message"][
                "content"
            ]

    response = harness.backend.run_vendor_onboarding_gateway(
        harness.plan,
        mail_env=dict(_MAIL_ENV),
        run_seconds=60,
        after_start=after_start,
        startup_delay=0.5,
    )

    assert response.error is None
    assert seen["text"] == "turn:gateway turn"
    assert response.raw["planned_shutdown"] is True
    assert response.raw["api_server"] == seen["api_info"]
    assert response.raw["scenario_id"] == "hermes-session-scenario"
    assert Path(response.raw["hermes_home"]).is_dir()
    assert "run_stats" in response.raw


def test_missing_hermes_cli_is_reported_by_both_entry_points(harness):
    (Path(harness.backend.hermes_root) / "cli.py").unlink()

    response = harness.backend.run_vendor_onboarding_gateway(
        harness.plan, mail_env=dict(_MAIL_ENV), run_seconds=1
    )

    assert response.error is not None
    assert "Hermes CLI not found" in response.error
    with pytest.raises(FileNotFoundError, match="Hermes CLI not found"):
        harness.backend.start_agent_session(
            plan=harness.plan, metadata={"mail_env": dict(_MAIL_ENV)}
        )


def test_start_agent_session_returns_a_protocol_session(harness, monkeypatch):
    _mode(monkeypatch, "ok")
    session = harness.backend.start_agent_session(
        plan=harness.plan, metadata={"mail_env": dict(_MAIL_ENV)}
    )
    harness.sessions.append(session)

    turn = session.send_user_message("hello", timeout_s=20)

    assert isinstance(session, HermesAgentSession)
    assert turn.text == "turn:hello"
    assert json.loads(
        (session.hermes_home / "config.yaml").read_text(encoding="utf-8")
    )["platforms"]["api_server"]["enabled"] is True


def test_terminal_trace_separates_cli_errors_from_cli_crashes(tmp_path):
    trace = tmp_path / "terminal-trace.jsonl"
    trace.write_text(
        "\n".join(
            json.dumps(event)
            for event in (
                {"classification": "success"},
                {"classification": "cli_error"},
                {"classification": "cli_error"},
                {"classification": "cli_crash"},
                {
                    "classification": "success",
                    "returncode": 0,
                    "stdout": "The application panicked (crashed).",
                },
            )
        )
        + "\nnot-json\n",
        encoding="utf-8",
    )

    stats = hermes_backend._collect_hermes_terminal_trace_stats(trace)

    assert stats == {
        "terminal_call_count": 5,
        "terminal_cli_error_count": 2,
        "terminal_cli_crash_count": 2,
    }
