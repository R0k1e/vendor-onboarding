"""OpenClaw native-session continuation regressions."""

import json

from eval_framework.backends.openclaw_backend import (
    _openclaw_declared_failure,
    _openclaw_retry_reason,
    _openclaw_should_discard_resident_gateway,
    _persistent_openclaw_session_key,
)


def test_openclaw_routing_key_survives_evaluator_restart(tmp_path):
    run_root = tmp_path / "run"
    run_root.mkdir()

    first = _persistent_openclaw_session_key(run_root)
    second = _persistent_openclaw_session_key(run_root)

    assert second == first
    assert first.startswith("agent:main:run-")
    persisted = json.loads((run_root / ".native_session_ids.json").read_text())
    assert persisted["openclaw"] == first


def test_openclaw_resume_honours_existing_native_routing_key(tmp_path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    expected = "agent:main:service-selected-routing-key"
    (run_root / ".native_session_ids.json").write_text(
        json.dumps({"openclaw": expected}), encoding="utf-8"
    )

    assert _persistent_openclaw_session_key(run_root) == expected


def test_compaction_abort_wrapped_as_stop_is_retryable_failure():
    parsed = {
        "payloads": [],
        "meta": {"aborted": True, "stopReason": "stop"},
    }
    stderr = (
        "Gateway agent failed; falling back to embedded: Error: gateway timeout "
        "after 630000ms\n"
        "[agent/embedded] embedded run timeout: timeoutMs=600000\n"
        "[openclaw] Suppressed AbortError: Unsubscribed during compaction\n"
    )

    declared = _openclaw_declared_failure(parsed, stderr)

    assert declared is True
    assert _openclaw_retry_reason(
        parsed,
        stderr,
        returncode=0,
        timed_out=False,
        provider_failure=None,
        declared_failure=declared,
    ) == "openclaw_compaction_timeout"


def test_gateway_timeout_discards_the_resident_gateway():
    assert _openclaw_should_discard_resident_gateway(
        {"retry_reason": "openclaw_compaction_timeout"}
    )
    assert _openclaw_should_discard_resident_gateway(
        {
            "retry_reason": "openclaw_gateway_error",
            "stdout": "gateway timeout after 1830000ms\nGateway target: ws://127.0.0.1:33821",
        }
    )
    assert not _openclaw_should_discard_resident_gateway(
        {
            "retry_reason": "openclaw_gateway_error",
            "stdout": "Request timed out before a response was generated.",
        }
    )
