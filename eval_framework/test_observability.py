import json

from eval_framework.runtime.observability import (
    preserve_runtime_files,
    persist_trajectory_manifest,
    persist_turn_artifact,
    runtime_provenance,
)
from eval_framework.agent_telemetry import dedupe_telemetry_rows
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    _gateway_usage_summary,
    _health_is_deterministic_infrastructure_failure,
)


def test_turn_artifact_is_durable_and_contains_request_response(tmp_path):
    path = persist_turn_artifact(
        run_root=tmp_path,
        backend="openclaw",
        turn_index=3,
        message="hello",
        raw={"returncode": 1, "stderr": "AbortError", "stats": {"input": 7}},
        started_at="2026-08-27T00:00:00Z",
        ended_at="2026-08-27T00:00:02Z",
        duration_s=2.0,
    )
    assert path == tmp_path / "trajectory" / "openclaw" / "turn-000003.json"
    payload = json.loads(path.read_text())
    assert payload["schema_version"] == 1
    assert payload["request"]["message"] == "hello"
    assert payload["response"]["stderr"] == "AbortError"
    assert not list(path.parent.glob("*.tmp"))
    resumed = persist_turn_artifact(
        run_root=tmp_path,
        backend="openclaw",
        turn_index=3,
        message="resumed",
        raw={"returncode": 0},
        started_at="2026-08-27T00:01:00Z",
        ended_at="2026-08-27T00:01:01Z",
        duration_s=1.0,
    )
    assert resumed.name == "turn-000004.json"
    assert json.loads(path.read_text())["request"]["message"] == "hello"


def test_telemetry_rows_are_deduplicated_at_persistence_boundary():
    row = {
        "sample_id": "native-event-1",
        "input_tokens": 100,
        "cached_input_tokens": 50,
        "output_tokens": 2,
    }
    assert dedupe_telemetry_rows([row, dict(row)]) == [row]


def test_telemetry_dedupe_falls_back_for_legacy_rows():
    row = {
        "source": "openclaw.sqlite",
        "session_id": "s1",
        "observed_at": "2026-08-27T00:00:00Z",
        "input_tokens": 100,
        "cached_input_tokens": 50,
        "output_tokens": 2,
    }
    assert len(dedupe_telemetry_rows([row, dict(row)])) == 1


def test_codex_duplicate_token_notifications_share_one_provider_call():
    first = {
        "source": "codex_session_jsonl:rollout.jsonl",
        "session_id": "s1",
        "observed_at": "2026-08-30T13:57:37.217Z",
        "input_tokens": 10458,
        "cached_input_tokens": 8960,
        "output_tokens": 226,
        "cumulative_input_tokens": 10458,
        "cumulative_cached_input_tokens": 8960,
        "cumulative_output_tokens": 226,
    }
    duplicate = {
        **first,
        "sample_id": "different-process-local-id",
        "observed_at": "2026-08-30T13:57:37.989Z",
    }

    assert dedupe_telemetry_rows([first, duplicate]) == [first]


def test_codex_empty_startup_token_marker_is_not_an_inference():
    marker = {
        "source": "codex_session_jsonl:rollout.jsonl",
        "session_id": "s1",
        "observed_at": "2026-08-30T13:57:31.859Z",
    }

    assert dedupe_telemetry_rows([marker]) == []


def test_gateway_usage_includes_auxiliary_calls_but_excludes_probes(tmp_path, monkeypatch):
    path = tmp_path / "gateway.log"
    events = [
        {"event": "inference_gateway.request.completed", "cache_key": "main", "usage": {"input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 5}},
        {"event": "inference_gateway.request.completed", "cache_key": "main", "usage": {"input_tokens": 200, "cached_input_tokens": 180, "output_tokens": 6}},
        {"event": "inference_gateway.request.completed", "cache_key": "memory", "usage": {"input_tokens": 50, "cached_input_tokens": 20, "output_tokens": 2}},
        {"event": "inference_gateway.request.completed", "cache_key": "vendor-onboarding-eval-inference-gateway", "benchmark_probe": True, "usage": {"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1}},
    ]
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    monkeypatch.setenv("VENDOR_GATEWAY_LOG_PATH", str(path))

    assert _gateway_usage_summary() == {
        "source": "inference_gateway_completed_requests",
        "inference_call_count": 3,
        "primary_inference_call_count": 2,
        "auxiliary_inference_call_count": 1,
        "failed_inference_request_count": 0,
        "cache_identity_count": 2,
        "input_tokens": 350,
        "cached_input_tokens": 280,
        "cache_write_tokens": 0,
        "output_tokens": 13,
    }


def test_gateway_usage_keeps_cache_reads_larger_than_the_uncached_input(
    tmp_path, monkeypatch
):
    """The Gateway's buckets are disjoint, so a cache read may dwarf the input.

    This is the ordinary shape of a cached conversation and it used to be
    clamped away: ``min(cached, input)`` read the disjoint counter as though
    the cache read were a slice of ``input_tokens``, so every gateway-sourced
    run reported ``cached == input`` and a cache rate of exactly 1.0.
    """

    path = tmp_path / "gateway.log"
    events = [
        {
            "event": "inference_gateway.request.completed",
            "cache_key": "main",
            "usage": {
                "input_tokens": 217,
                "cached_input_tokens": 3584,
                "cache_write_tokens": 64,
                "output_tokens": 41,
            },
        },
        {
            "event": "inference_gateway.request.completed",
            "cache_key": "main",
            "usage": {
                "input_tokens": 306,
                "cached_input_tokens": 3584,
                "cache_write_tokens": 0,
                "output_tokens": 41,
            },
        },
    ]
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    monkeypatch.setenv("VENDOR_GATEWAY_LOG_PATH", str(path))

    summary = _gateway_usage_summary()
    assert summary is not None
    assert summary["input_tokens"] == 523
    assert summary["cached_input_tokens"] == 7168
    assert summary["cache_write_tokens"] == 64
    assert summary["output_tokens"] == 82


def test_gateway_usage_counts_real_calls_using_fallback_cache_key(
    tmp_path, monkeypatch
):
    path = tmp_path / "gateway.log"
    event = {
        "event": "inference_gateway.request.completed",
        "cache_key": "vendor-onboarding-eval-inference-gateway",
        "cache_key_explicit": False,
        "usage": {"input_tokens": 120, "cached_input_tokens": 90, "output_tokens": 7},
    }
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    monkeypatch.setenv("VENDOR_GATEWAY_LOG_PATH", str(path))

    summary = _gateway_usage_summary()
    assert summary is not None
    assert summary["inference_call_count"] == 1
    assert summary["input_tokens"] == 120
    assert summary["cached_input_tokens"] == 90


def test_compaction_protocol_failure_is_deterministic_infrastructure_failure():
    assert _health_is_deterministic_infrastructure_failure(
        {"inference_error_kind": "compaction_protocol"}
    )
    assert not _health_is_deterministic_infrastructure_failure(
        {"inference_error_kind": "provider_unavailable"}
    )


def test_gateway_usage_survives_log_append_across_process_restart(
    tmp_path, monkeypatch
):
    path = tmp_path / "gateway.log"
    first = {
        "event": "inference_gateway.request.completed",
        "cache_key": "main",
        "usage": {"input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 5},
    }
    second = {
        "event": "inference_gateway.request.completed",
        "cache_key": "main",
        "usage": {"input_tokens": 200, "cached_input_tokens": 180, "output_tokens": 6},
    }
    path.write_text(json.dumps(first) + "\n", encoding="utf-8")
    # ``inference_gateway.sh restart`` now opens this path in append mode.
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(second) + "\n")
    monkeypatch.setenv("VENDOR_GATEWAY_LOG_PATH", str(path))

    summary = _gateway_usage_summary()
    assert summary is not None
    assert summary["inference_call_count"] == 2
    assert summary["input_tokens"] == 300
    assert summary["cached_input_tokens"] == 260
    assert summary["output_tokens"] == 11


def test_native_runtime_files_are_copied_atomically_into_run_root(tmp_path):
    runtime = tmp_path / "runtime"
    (runtime / "sessions" / "nested").mkdir(parents=True)
    (runtime / "sessions" / "nested" / "session.jsonl").write_text(
        '{"type":"assistant"}\n', encoding="utf-8"
    )

    copied = preserve_runtime_files(
        run_root=tmp_path / "run",
        category="codex_runtime",
        source_root=runtime,
        patterns=("sessions/**/*.jsonl",),
    )

    assert copied == ["codex_runtime/sessions/nested/session.jsonl"]
    assert (
        tmp_path / "run" / "codex_runtime" / "sessions" / "nested" / "session.jsonl"
    ).read_text(encoding="utf-8") == '{"type":"assistant"}\n'


def test_runtime_provenance_is_versioned_and_redacts_route_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "VENDOR_GATEWAY_URL",
        "https://user:secret@example.test:8788/v1?token=secret",
    )
    provenance = runtime_provenance(
        backend="openclaw",
        model="gpt-5.4",
        run_root=tmp_path / "run",
    )
    assert provenance["schema_version"] == 1
    assert provenance["backend"] == "openclaw"
    assert provenance["model"] == "gpt-5.4"
    assert provenance["requested_harness_version"] == "2026.9.1"
    assert provenance["runtime_image"] == "vendor-onboarding-eval"
    assert provenance["harness_package"] == {
        "kind": "npm",
        "name": "openclaw",
        "version": "2026.9.1",
    }
    assert provenance["source"]["locked_revision"] == (
        "ad6fe23aecb9b833d68139b0ddc9f239b894d2f1"
    )
    assert provenance["gateway_url"] == "https://example.test:8788/v1"
    assert "secret" not in json.dumps(provenance)


def test_trajectory_manifest_indexes_all_export_classes(tmp_path):
    provenance = {"schema_version": 1, "backend": "hermes", "model": "gpt-5.4"}
    (tmp_path / "result.json").write_text("{}\n")
    (tmp_path / "trajectory" / "hermes" / "turn-000001.json").parent.mkdir(
        parents=True
    )
    (tmp_path / "trajectory" / "hermes" / "turn-000001.json").write_text(
        '{"duration_s": 1.5}\n'
    )
    path = persist_trajectory_manifest(
        run_root=tmp_path,
        provenance=provenance,
        complete=False,
        observed_through_day=4,
    )
    payload = json.loads(path.read_text())
    assert payload["schema_version"] == 1
    assert payload["observed_through_day"] == 4
    assert payload["provenance"] == provenance
    assert payload["files"]["provider_health"] == "provider_health.json"
    assert payload["inventory_schema_version"] == 1
    assert payload["artifact_inventory"]["result"]["files"][0]["exists"] is True
    assert payload["artifact_inventory"]["turns"]["files"][0]["path"].endswith(
        "turn-000001.json"
    )
    assert payload["turn_artifact_stats"] == {
        "count": 1,
        "duration_s": 1.5,
        "duration_count": 1,
    }


