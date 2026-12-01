"""Codex turn termination tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from eval_framework.backends.codex_backend import (
    CodexBackend,
    CodexSession,
    CodexTurnResult,
    _run_codex_streaming,
)


def _fake_codex_script(*, terminal: bool, sleep_s: float) -> str:
    events = [
        {
            "type": "item.completed",
            "item": {"text": "completed turn"},
            "usage": {"input_tokens": 2, "output_tokens": 1},
        }
    ]
    if terminal:
        events.append(
            {
                "type": "event_msg",
                "payload": {"type": "task_complete"},
            }
        )
    return (
        "import json, sys, time\n"
        "sys.stdin.read()\n"
        f"events = {json.dumps(events)!r}\n"
        "for event in json.loads(events):\n"
        "    print(json.dumps(event), flush=True)\n"
        f"time.sleep({sleep_s})\n"
    )


def _run_fake(tmp_path: Path, *, terminal: bool, sleep_s: float, timeout_s=None):
    return _run_codex_streaming(
        [sys.executable, "-c", _fake_codex_script(terminal=terminal, sleep_s=sleep_s)],
        message="turn",
        cwd=tmp_path,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        timeout_s=timeout_s,
    )


def test_task_complete_ends_a_persistent_codex_process(tmp_path):
    started = time.monotonic()
    process, stdout, _stderr, timed_out, terminal_seen, forced = _run_fake(
        tmp_path, terminal=True, sleep_s=30
    )

    assert time.monotonic() - started < 5
    assert process.returncode is not None
    assert json.loads(stdout.splitlines()[-1])["payload"]["type"] == "task_complete"
    assert timed_out is False
    assert terminal_seen is True
    assert forced is True


def test_without_task_complete_existing_timeout_path_remains_active(tmp_path):
    _process, _stdout, _stderr, timed_out, terminal_seen, forced = _run_fake(
        tmp_path, terminal=False, sleep_s=30, timeout_s=0.2
    )

    assert timed_out is True
    assert terminal_seen is False
    assert forced is False


def test_session_uses_backend_timeout_when_delivery_has_no_override(
    tmp_path, monkeypatch
):
    backend = CodexBackend(model="gpt-5.4", timeout=300)
    observed: dict[str, float | None] = {}

    def fake_run_turn(message, **kwargs):
        observed["timeout_s"] = kwargs["timeout_s"]
        return CodexTurnResult(completed=True, text="done", raw={})

    monkeypatch.setattr(backend, "run_turn", fake_run_turn)
    session = CodexSession(
        backend=backend,
        plan=SimpleNamespace(metadata={"run_root": str(tmp_path)}),
        codex_home=tmp_path / "home",
        agent_workdir=tmp_path / "work",
        env={},
    )

    session.send("turn")

    assert observed["timeout_s"] == 300


def test_session_delivery_timeout_overrides_backend_default(tmp_path, monkeypatch):
    backend = CodexBackend(model="gpt-5.4", timeout=300)
    observed: dict[str, float | None] = {}

    def fake_run_turn(message, **kwargs):
        observed["timeout_s"] = kwargs["timeout_s"]
        return CodexTurnResult(completed=True, text="done", raw={})

    monkeypatch.setattr(backend, "run_turn", fake_run_turn)
    session = CodexSession(
        backend=backend,
        plan=SimpleNamespace(metadata={"run_root": str(tmp_path)}),
        codex_home=tmp_path / "home",
        agent_workdir=tmp_path / "work",
        env={},
    )

    session.send("turn", timeout_s=12)

    assert observed["timeout_s"] == 12


def test_gateway_provider_uses_local_compaction(tmp_path):
    backend = CodexBackend(
        model="gpt-5.4",
        codex_base_url="http://127.0.0.1:9999/v1",
        codex_api_key="test-key",
    )
    backend._write_explicit_provider_config(codex_home=tmp_path, env={})

    config = (tmp_path / "config.toml").read_text(encoding="utf-8")
    assert 'name = "Vendor Gateway"' in config
    assert "requires_openai_auth = true" in config
    assert 'wire_api = "responses"' in config
