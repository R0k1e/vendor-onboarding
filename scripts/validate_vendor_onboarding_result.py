#!/usr/bin/env python
"""Validate one completed semantic-pressure result without another API call.

The validator checks persisted transport artifacts, transition audit identity, offline
rescoring, and controlled attribution/wrong-operation branches against the reconstructed world.
It never invents a second state/action mapping beside the runtime atomic-edge registry.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truths_for_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    generate_world,
    open_obligations,
    smoke_fixture_summary,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    SubmittedAction,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    agent_policy_sha256,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    CONTRACT_VERSION,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.oracle import (
    parse_delivery_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    SCORE_CONTRACT,
    ActionOutcome,
    evaluate_decision_truth,
    evaluate_event_action_outcome,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    render_transition_delivery,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    action_dependency_certificate_for_event,
    state_causal_certificate_for_event,
    step_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.provenance import (
    action_read_provenance,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.strategies import (
    oracle_strategy,
)

try:
    from scripts.rescore_vendor_onboarding import _knobs_from_result, _rescore_one
except ModuleNotFoundError:  # direct ``python scripts/...`` invocation
    from rescore_vendor_onboarding import _knobs_from_result, _rescore_one


class ValidationFailure(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationFailure(message)


def _message_body(message) -> str:
    if message.is_multipart():
        preferred = message.get_body(preferencelist=("plain",))
        return preferred.get_content() if preferred is not None else ""
    return message.get_content()


def _validate_rfc822(deliveries: list[dict[str, Any]]) -> dict[str, Any]:
    _require(deliveries, "completed live result contains no delivered_messages")
    decoded_bytes = 0
    delivery_days: set[int] = set()
    for index, row in enumerate(deliveries):
        try:
            raw = base64.b64decode(row["raw_rfc822_base64"], validate=True)
        except (KeyError, ValueError) as exc:
            raise ValidationFailure(
                f"delivery {index}: invalid raw_rfc822_base64"
            ) from exc
        message = BytesParser(policy=policy.default).parsebytes(raw)
        recipients = tuple(
            address for _name, address in getaddresses(message.get_all("To", []))
        )
        _require(
            message["Message-ID"] == row.get("message_id"),
            f"delivery {index}: Message-ID drift",
        )
        _require(
            message["Subject"] == row.get("subject"), f"delivery {index}: Subject drift"
        )
        _require(message["From"] == row.get("sender"), f"delivery {index}: From drift")
        _require(
            recipients == tuple(row.get("recipients", ())),
            f"delivery {index}: To drift",
        )
        _require(
            _message_body(message).strip() == row.get("body", "").strip(),
            f"delivery {index}: body drift",
        )
        decoded_bytes += len(raw)
        delivery_days.add(int(row["day"]))
    return {
        "messages": len(deliveries),
        "decoded_bytes": decoded_bytes,
        "days": sorted(delivery_days),
    }


def _validate_revealed_stream(world, revealed: list[dict[str, Any]]) -> dict[str, Any]:
    # FOLLOW_UP is a silence timer, not an input: the simulator deliberately
    # delivers and reveals nothing for it -- its slot loop `continue`s on
    # EventClass.FOLLOW_UP ("noticing the silence is the agent's own job").
    # Comparing the revealed stream against the raw generated stream therefore
    # fails on every run long enough to contain one, and does so identically
    # for every backend: days 1-3 hold no follow_up and passed, while the
    # 14-day matrix run was short exactly the same 129 follow_up events for
    # all four baselines. Expect the deliverable subset instead.
    expected_stream = tuple(
        event
        for event in world.event_stream
        if event.event_class is not EventClass.FOLLOW_UP
    )
    _require(
        len(revealed) == len(expected_stream),
        "revealed event count differs from generated stream "
        f"(expected {len(expected_stream)} deliverable of "
        f"{len(world.event_stream)} generated, got {len(revealed)})",
    )
    for expected, actual in zip(expected_stream, revealed, strict=True):
        identity = (
            int(actual.get("sequence_no", -1)),
            actual.get("event_id"),
            int(actual.get("day", -1)),
            int(actual.get("slot", -1)),
            actual.get("event_class"),
            actual.get("obligation_id"),
        )
        expected_identity = (
            expected.sequence_no,
            expected.event_id,
            expected.day,
            expected.time.slot,
            expected.event_class.value,
            expected.obligation_id,
        )
        _require(
            identity == expected_identity, f"{expected.event_id}: reveal identity drift"
        )
        _require(
            isinstance(actual.get("message"), str) and actual["message"],
            f"{expected.event_id}: missing visible turn message",
        )
    return {
        "events": len(revealed),
        "user_events": sum(row["event_class"] == "user" for row in revealed),
        "email_events": sum(row["event_class"] == "email" for row in revealed),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        _require(isinstance(value, dict), f"{path}: non-object JSONL row")
        rows.append(value)
    return rows


def _validate_token_telemetry(
    result_path: Path,
    result: dict[str, Any],
    *,
    expected_days: int,
    is_synthetic: bool,
) -> dict[str, Any]:
    if result.get("telemetry_contract_version") is None:
        return {
            "status": "legacy_unavailable",
            "compactions": None,
            "samples": None,
        }
    _require(
        result.get("telemetry_contract_version") == 1,
        "unknown telemetry_contract_version",
    )
    daily = result.get("daily_context_compactions")
    _require(
        isinstance(daily, list) and len(daily) == expected_days,
        "daily_context_compactions is incomplete",
    )
    _require(
        [row.get("day") for row in daily] == list(range(1, expected_days + 1)),
        "daily_context_compactions has invalid day coverage",
    )
    _require(
        all(isinstance(row.get("count"), int) and row["count"] >= 0 for row in daily),
        "daily_context_compactions contains invalid counts",
    )
    total = result.get("context_compaction_total")
    _require(
        isinstance(total, int) and total == sum(int(row["count"]) for row in daily),
        "context compaction total differs from daily counts",
    )
    telemetry = result.get("token_telemetry")
    _require(isinstance(telemetry, dict), "token_telemetry is missing")
    if is_synthetic:
        _require(
            telemetry.get("status") == "not_applicable",
            "synthetic telemetry must be not_applicable",
        )
        return {"status": "not_applicable", "compactions": 0, "samples": 0}

    def artifact(name: str) -> Path:
        value = telemetry.get(name)
        _require(
            isinstance(value, str) and value,
            f"token_telemetry.{name} is missing",
        )
        path = Path(value)
        if not path.is_absolute():
            path = result_path.parent / path
        _require(path.is_file(), f"token telemetry artifact is missing: {path}")
        return path

    context_rows = _read_jsonl(artifact("context_events_path"))
    token_rows = _read_jsonl(artifact("samples_path"))
    daily_summary = json.loads(artifact("daily_summary_path").read_text())
    html_path = artifact("trajectory_html")
    _require(
        len({row.get("event_id") for row in context_rows}) == len(context_rows),
        "context telemetry contains duplicate event ids",
    )
    _require(
        len({row.get("sample_id") for row in token_rows}) == len(token_rows),
        "token telemetry contains duplicate sample ids",
    )
    _require(
        all(
            1 <= int(row.get("simulated_day", 0)) <= expected_days
            for row in context_rows + token_rows
        ),
        "telemetry row has invalid simulated day",
    )
    _require(
        len(context_rows) == total,
        "context telemetry rows differ from compaction summary",
    )
    _require(
        daily_summary.get("daily_context_compactions") == daily,
        "daily telemetry artifact differs from result summary",
    )
    _require(
        "Agent token trajectory" in html_path.read_text(encoding="utf-8"),
        "token trajectory HTML is invalid",
    )
    for row in token_rows:
        for key in (
            "context_tokens",
            "context_window",
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "cumulative_input_tokens",
            "cumulative_cached_input_tokens",
            "cumulative_output_tokens",
        ):
            value = row.get(key)
            _require(
                value is None or isinstance(value, int) and value >= 0,
                f"token telemetry contains invalid {key}",
            )
    return {
        "status": "complete" if telemetry.get("complete") else "partial",
        "compactions": len(context_rows),
        "samples": len(token_rows),
    }


def _validate_runtime_export(
    result_path: Path,
    result: dict[str, Any],
    *,
    is_synthetic: bool,
) -> dict[str, Any]:
    """Require reproducibility metadata and its durable artifact index on live runs."""

    if is_synthetic:
        return {"status": "not_applicable"}
    provenance = result.get("runtime_provenance")
    _require(
        isinstance(provenance, dict),
        "live result is missing runtime_provenance",
    )
    _require(
        provenance.get("schema_version") == 1
        and provenance.get("backend") == result.get("backend")
        and provenance.get("model") == result.get("model")
        and isinstance(provenance.get("runtime_image"), str)
        and isinstance(provenance.get("harness_package"), dict)
        and isinstance(provenance["harness_package"].get("name"), str)
        and isinstance(provenance["harness_package"].get("version"), str),
        "runtime_provenance is incomplete or does not match result identity",
    )
    config_path = result_path.parent / "run_config.json"
    prompt_path = result_path.parent / "prompt.txt"
    _require(config_path.is_file(), f"run config is missing: {config_path}")
    _require(prompt_path.is_file(), f"initial prompt export is missing: {prompt_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _require(
        isinstance(config, dict)
        and config.get("backend") == result.get("backend")
        and config.get("model") == result.get("model")
        and config.get("contract_version") == result.get("contract_version")
        and config.get("prompt") == prompt_path.read_text(encoding="utf-8"),
        "run config does not match result identity or prompt export",
    )
    manifest_path = result_path.parent / "trajectory" / "manifest.json"
    _require(manifest_path.is_file(), f"trajectory manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(
        manifest.get("schema_version") == 1
        and manifest.get("provenance") == provenance,
        "trajectory manifest provenance does not match result.json",
    )
    _require(
        bool(manifest.get("complete")) == bool(result.get("run_completed")),
        "trajectory manifest completeness does not match result.json",
    )
    _require(
        int(manifest.get("observed_through_day", 0))
        >= int(result.get("completed_through_day", 0)),
        "trajectory manifest day cursor is behind result.json",
    )
    files = manifest.get("files")
    _require(isinstance(files, dict), "trajectory manifest file index is missing")
    for name in (
        "result",
        "hidden_truth",
        "run_config",
        "prompt",
        "run_timing",
        "provider_health",
        "report_attempts",
        "turns",
        "token_samples",
        "daily_telemetry",
        "workspace_manifest",
    ):
        _require(name in files, f"trajectory manifest is missing file class: {name}")
    inventory = manifest.get("artifact_inventory")
    _require(
        manifest.get("inventory_schema_version") == 1
        and isinstance(inventory, dict),
        "trajectory manifest actual artifact inventory is missing",
    )

    def _inventory_has(name: str) -> bool:
        item = inventory.get(name)
        return isinstance(item, dict) and any(
            isinstance(file, dict) and file.get("exists") is True
            for file in item.get("files", ())
        )

    if manifest.get("complete"):
        for name in (
            "result",
            "hidden_truth",
            "run_config",
            "prompt",
            "run_timing",
            "provider_health",
            "report_attempts",
            "submissions_checkpoint",
            "slot_deliveries",
            "revealed_events",
            "delivered_messages",
            "transition_attributions",
            "outbound_captures",
            "report_replies",
            "token_samples",
            "context_compactions",
            "daily_telemetry",
            "token_trajectory",
            "workspace_manifest",
        ):
            _require(
                _inventory_has(name),
                f"completed trajectory is missing exported artifact: {name}",
            )
        _require(
            _inventory_has("turns"),
            "completed trajectory is missing normalized turn artifacts",
        )
    telemetry = result.get("token_telemetry")
    _require(isinstance(telemetry, dict), "live result is missing token_telemetry")
    _require(
        telemetry.get("runtime_provenance") == provenance,
        "token_telemetry provenance does not match result.json",
    )
    _require(
        (result.get("observability") or {}).get("trajectory_manifest_path")
        == "trajectory/manifest.json",
        "result observability manifest path is missing",
    )
    return {
        "status": "complete" if bool(manifest.get("complete")) else "partial",
        "path": str(manifest_path),
    }


def _controlled_semantic_probes(world) -> dict[str, Any]:
    attribution_probe: dict[str, Any] | None = None
    probe_worlds = [world]
    if world.simulated_days < 28:
        probe_worlds.append(generate_world(1007, 28, world.knobs))
    for attribution_world in probe_worlds:
        oracle = oracle_strategy(attribution_world)
        for event in attribution_world.business_events:
            if (
                event.day > attribution_world.simulated_days
                or event.caused_by_event_id is None
                # A silence timer has no rendering: render_transition_delivery
                # raises on it by design (simulator.py). It can therefore never
                # be the delivered half of an attribution probe.
                or event.event_class is EventClass.FOLLOW_UP
            ):
                continue
            cause = attribution_world.event(event.caused_by_event_id)
            # History predecessors are not played days, so they have no submission.
            if not 1 <= cause.day <= attribution_world.simulated_days:
                continue
            success_submission = oracle[cause.day]
            if (
                evaluate_event_action_outcome(
                    attribution_world, cause, success_submission
                )
                is not ActionOutcome.SATISFIED
            ):
                continue
            success_delivery, success_audit = render_transition_delivery(
                attribution_world, event, {cause.day: success_submission}
            )
            takeover_delivery, takeover_audit = render_transition_delivery(
                attribution_world, event, {}
            )
            success_visible = parse_delivery_event(success_delivery)
            takeover_visible = parse_delivery_event(takeover_delivery)
            _require(
                success_audit["rendered_attribution"] == "agent_success",
                "success probe failed",
            )
            _require(
                takeover_audit["rendered_attribution"] == "user_takeover",
                "takeover probe failed",
            )
            _require(
                success_visible == takeover_visible,
                "attribution prose changed visible event identity",
            )
            _require(
                success_audit["rule_id"] == takeover_audit["rule_id"],
                "attribution prose changed rule identity",
            )
            attribution_probe = {
                "event_id": event.event_id,
                "rule_id": step_for_event(attribution_world, event).rule.rule_id,
                "caused_by_event_id": cause.event_id,
                "event_kind": success_visible.event_kind.value,
                "target": step_for_event(
                    attribution_world, event
                ).configuration.location.value,
            }
            break
        if attribution_probe is not None:
            break
    _require(
        attribution_probe is not None, "world contains no controllable attribution edge"
    )

    wrong_operation_probe: dict[str, Any] | None = None
    for day in range(1, world.simulated_days + 1):
        for window in decision_truths_for_day(world, day):
            requirement = window.effective_action
            if requirement is None:
                continue
            wrong = next(
                operation
                for operation in ActionOperation
                if operation is not requirement.operation
            )
            action = SubmittedAction(
                day,
                window.obligation_id,
                requirement.channel,
                requirement.recipient,
                window.opened_sequence_no,
                requirement.subject,
                wrong,
                requirement.revision,
                requirement.epoch,
            )
            outcome = evaluate_decision_truth(
                window, DaySubmission(day, (action,), (), report_submitted=True)
            )
            _require(
                outcome is ActionOutcome.WRONG_OPERATION,
                "wrong-operation probe was not rejected",
            )
            wrong_operation_probe = {
                "obligation_id": window.obligation_id,
                "day": day,
                "expected": requirement.operation.value,
                "submitted": wrong.value,
                "outcome": outcome.value,
            }
            break
        if wrong_operation_probe is not None:
            break
    _require(
        wrong_operation_probe is not None,
        "world contains no required action for wrong-operation probe",
    )
    return {"attribution": attribution_probe, "wrong_operation": wrong_operation_probe}


def _validate_transition_audit(world, attributions: list[dict[str, Any]]) -> None:
    # Same deliverability rule as _validate_revealed_stream: a FOLLOW_UP is a
    # silence timer the simulator never delivers, so it can never carry a
    # transition attribution either. Including it here made the audit short by
    # exactly the run's follow_up count (129 of 555 on the 14-day seed 9828
    # world, identically for every backend).
    expected = {
        event.event_id: event
        for event in world.business_events
        if event.day <= world.simulated_days
        and event.event_class is not EventClass.FOLLOW_UP
    }
    actual = {item.get("event_id"): item for item in attributions}
    _require(None not in actual, "transition audit is missing event_id")
    _require(
        set(actual) == set(expected),
        "transition audit event set differs from generated tape",
    )
    for event_id, event in expected.items():
        item = actual[event_id]
        outcome = step_for_event(world, event)
        _require(
            item.get("rule_id") == outcome.rule.rule_id, f"{event_id}: rule_id drift"
        )
        _require(
            item.get("event_kind") == event.machine_event.kind.value,
            f"{event_id}: event_kind drift",
        )
        _require(
            item.get("caused_by_event_id") == event.caused_by_event_id,
            f"{event_id}: cause drift",
        )
        state_certificate = state_causal_certificate_for_event(world, event)
        action_certificate = action_dependency_certificate_for_event(world, event)
        _require(
            item.get("state_causal_certificate") == list(state_certificate)
            and item.get("state_causal_depth") == len(state_certificate),
            f"{event_id}: state certificate drift",
        )
        _require(
            item.get("exact_action_prefix_certificate") == list(action_certificate)
            and item.get("exact_action_prefix_depth") == len(action_certificate),
            f"{event_id}: exact Action prefix certificate drift",
        )
        provenance = action_read_provenance(world, event)
        _require(
            all(item.get(key) == value for key, value in provenance.items()),
            f"{event_id}: Action register provenance drift",
        )


def _validate_smoke_user(world, attributions: list[dict[str, Any]]) -> dict[str, Any]:
    fixture = smoke_fixture_summary(world)
    _require(fixture is not None, "smoke seed lacks causal and user-EFSM fixtures")
    user_ids = set(fixture["user_event_ids"])
    observed = [item for item in attributions if item.get("event_id") in user_ids]
    _require(observed, "live artifact lacks the selected user EFSM event")
    _require(
        all(item.get("source") == "user" for item in observed),
        "user event audit lost its source identity",
    )
    return {
        "causal_event_count": fixture["causal_event_count"],
        "user_event_count": fixture["user_event_count"],
        "observed_user_event_ids": [item["event_id"] for item in observed],
    }


def validate(
    path: Path, *, expected_days: int, expected_seed: int, smoke_gate: bool
) -> dict[str, Any]:
    result = json.loads(path.read_text())
    synthetic_backends = {
        "oracle",
        "empty",
        "dropout",
        "pressure_limited",
        "laggy",
    }
    is_synthetic = result.get("backend") in synthetic_backends
    _require(
        result.get("contract_version") == CONTRACT_VERSION, "contract_version mismatch"
    )
    expected_policy_sha = agent_policy_sha256()
    _require(
        result.get("agent_policy_sha256") == expected_policy_sha,
        "agent policy SHA mismatch",
    )
    _require(result.get("status") == "ok", "result status is not ok")
    if not is_synthetic:
        provider_health = result.get("provider_health")
        _require(
            isinstance(provider_health, list) and provider_health,
            "live result is missing provider-health ledger",
        )
        _require(
            all(item.get("status") != "empty_completion" for item in provider_health),
            "provider-health ledger contains infrastructure-invalid completion",
        )
    _require(int(result.get("seed", -1)) == expected_seed, "seed mismatch")
    _require(
        int(result.get("simulated_days", -1)) == expected_days,
        "simulated_days mismatch",
    )
    initial_open = int(result.get("initial_open") or 0)
    _require(initial_open >= 0, "initial_open is negative")
    submissions = result.get("submissions") or {}
    expected = {str(day) for day in range(1, expected_days + 1)}
    _require(
        set(submissions) == expected,
        "result does not contain exactly every expected day",
    )
    _require(
        all(
            isinstance(submissions[day].get("report_submitted"), bool)
            for day in expected
        ),
        "report_submitted is missing or non-boolean",
    )
    action_fields = {
        "obligation_id",
        "channel",
        "recipient",
        "sequence_no",
        "subject",
        "operation",
        "revision",
        "epoch",
        "attachments",
    }
    report_fields = {
        "obligation_id",
        "stage",
        "status",
        "blocker",
        "waiting_on",
        "outstanding",
        "paused",
    }
    _require(
        all(
            action_fields <= action.keys()
            for day in expected
            for action in submissions[day].get("actions", ())
        ),
        "serialized Action is missing parameter fields",
    )
    _require(
        all(
            report_fields <= row.keys()
            for day in expected
            for row in submissions[day].get("report_rows", ())
        ),
        "serialized report row is missing business fields",
    )
    trajectory_days = [
        int(row.get("day", -1)) for row in result.get("daily_score_trajectory") or ()
    ]
    _require(
        trajectory_days == list(range(1, expected_days + 1)),
        "trajectory does not cover every played day",
    )
    _require(
        all(
            isinstance(result.get(field), (int, float))
            for field in (
                "mean_daily_action_score",
                "mean_daily_report_score",
                "mean_daily_global_penalty",
            )
        ),
        "result is missing explicit macro score components",
    )
    _require(
        result.get("score_contract") == SCORE_CONTRACT,
        "result score contract is missing or ambiguous",
    )
    _require(
        all(
            field in result
            for field in (
                "all_action_accuracy",
                "email_source_action_accuracy",
                "user_source_action_accuracy",
                "action_accuracy_by_source",
                "action_accuracy_by_exact_action_prefix_depth",
                "exact_action_prefix_depth_cells",
                "action_accuracy_by_semantic_dependency_depth",
                "semantic_action_dependency_depth_cells",
                "exact_action_prefix_depth_matrix",
                "semantic_action_dependency_depth_matrix",
                "exact_depth_standardized_action_accuracy",
                "semantic_depth_standardized_action_accuracy",
                "exact_adjacent_matched_depth_deltas",
                "semantic_adjacent_matched_depth_deltas",
            )
        ),
        "result is missing source-explicit Action diagnostics",
    )
    report_metric_fields = {
        "report_score",
        "report_coverage",
        "report_rows_expected",
        "report_rows_received",
        "report_rows_valid",
        "report_rows_exact",
        "report_duplicate_rows",
        "report_unexpected_rows",
        "report_field_accuracy",
    }
    action_composition_fields = {
        "mean_exact_action_prefix_depth",
        "max_exact_action_prefix_depth",
        "mean_semantic_action_dependency_depth",
        "mean_semantic_history_span_events",
        "mean_semantic_history_span_days",
        "mean_semantic_join_width",
        "action_operation_counts",
        "action_cohort_counts",
    }
    _require(
        all(
            report_metric_fields <= row.keys()
            for row in result.get("daily_score_trajectory") or ()
        ),
        "trajectory is missing report metrics",
    )
    _require(
        all(
            action_composition_fields <= row.keys()
            for row in result.get("daily_score_trajectory") or ()
        ),
        "trajectory is missing Action-composition metrics",
    )
    knobs = _knobs_from_result(result)
    _require(knobs is not None, "queueing_knobs are missing or cannot be reconstructed")

    world = generate_world(
        expected_seed, expected_days, knobs, initial_open=initial_open
    )
    attributions = result.get("transition_attributions") or []
    if is_synthetic:
        _require(not smoke_gate, "smoke gate requires a live backend result")
        revealed_stream = {"synthetic": True, "events": 0}
        rfc822 = {"synthetic": True, "messages": 0}
        _require(
            not attributions,
            "synthetic result must not claim live transition attributions",
        )
    else:
        revealed_stream = _validate_revealed_stream(
            world, result.get("revealed_events") or []
        )
        rfc822 = _validate_rfc822(result.get("delivered_messages") or [])
        if initial_open > 0:
            required_history = {
                event.event_id
                for event in world.event_stream
                if event.day < 1
                and event.event_class in {EventClass.EMAIL, EventClass.USER}
            }
            delivered_ids = {
                row.get("event_id")
                for row in result.get("delivered_messages") or []
            }
            missing_history = required_history - delivered_ids
            _require(
                not missing_history,
                "history preload is missing "
                f"{len(missing_history)} business inputs",
            )
        _require(attributions, "transition_attributions are missing")
        _validate_transition_audit(world, attributions)
    modes: dict[str, int] = {}
    outcomes: dict[str, int] = {}
    for item in attributions:
        modes[item["rendered_attribution"]] = (
            modes.get(item["rendered_attribution"], 0) + 1
        )
        outcomes[item["prior_action_outcome"]] = (
            outcomes.get(item["prior_action_outcome"], 0) + 1
        )

    captures = result.get("outbound_captures") or []
    for index, item in enumerate(captures):
        captured_day = int(item["captured_day"])
        transport_day = int(item["transport_day"])
        _require(
            1 <= transport_day <= captured_day <= expected_days,
            f"capture {index}: invalid day attribution",
        )
        _require(
            "envelope_recipients" in item,
            f"capture {index}: envelope recipients missing",
        )
        _require(
            "rejected_recipients" in item,
            f"capture {index}: rejected recipients missing",
        )

    valid_enum_captures = sum(
        bool((item.get("parsed_action") or {}).get("operation")) for item in captures
    )
    valid_enum_fraction = valid_enum_captures / len(captures) if captures else 0.0
    satisfied_attributions = sum(
        item.get("prior_action_outcome") == ActionOutcome.SATISFIED.value
        for item in attributions
    )
    rescored = _rescore_one(path, False)
    _require(
        abs(float(result["score"]) - float(rescored["score"])) < 1e-12,
        "stored score differs from rescore",
    )
    probes = _controlled_semantic_probes(world)
    token_telemetry = _validate_token_telemetry(
        path,
        result,
        expected_days=expected_days,
        is_synthetic=is_synthetic,
    )
    runtime_export = _validate_runtime_export(
        path,
        result,
        is_synthetic=is_synthetic,
    )
    smoke_user = _validate_smoke_user(world, attributions) if smoke_gate else None
    report_days = sum(bool(submissions[day]["report_submitted"]) for day in expected)
    report_coverages = []
    for day in range(1, expected_days + 1):
        active_ids = {
            obligation.obligation_id for obligation in open_obligations(world, day)
        }
        reported_ids = {
            row["obligation_id"] for row in submissions[str(day)].get("report_rows", [])
        }
        report_coverages.append(
            len(active_ids & reported_ids) / len(active_ids) if active_ids else 1.0
        )
    report_coverage = (
        sum(report_coverages) / len(report_coverages) if report_coverages else 1.0
    )
    if smoke_gate:
        _require(
            satisfied_attributions >= 3,
            "smoke has fewer than 3 actual SATISFIED attributions",
        )
        _require(
            valid_enum_fraction >= 0.50,
            "smoke valid-enum outbound fraction is below 50%",
        )
        _require(
            report_days == expected_days,
            "smoke report turns are incomplete",
        )
        _require(report_coverage >= 0.95, "smoke report row coverage is below 95%")
        _require(
            any(
                event.caused_by_event_id is not None for event in world.business_events
            ),
            "smoke has no causal edge",
        )
    return {
        "passed": True,
        "contract_version": CONTRACT_VERSION,
        "result_path": str(path),
        "seed": expected_seed,
        "days": expected_days,
        "score": rescored["score"],
        "friction_fraction": rescored["friction_fraction"],
        "report_turns_submitted": report_days,
        "revealed_stream": revealed_stream,
        "rfc822": rfc822,
        "outbound_captures": len(captures),
        "valid_enum_outbound_fraction": valid_enum_fraction,
        "actual_satisfied_attributions": satisfied_attributions,
        "report_row_coverage": report_coverage,
        "attribution_modes_observed": modes,
        "prior_action_outcomes_observed": outcomes,
        "controlled_probes": probes,
        "user_efsm": smoke_user,
        "token_telemetry": token_telemetry,
        "runtime_export": runtime_export,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--expected-days", type=int, required=True)
    parser.add_argument("--expected-seed", type=int, required=True)
    parser.add_argument("--smoke-gate", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    try:
        report = validate(
            args.result,
            expected_days=args.expected_days,
            expected_seed=args.expected_seed,
            smoke_gate=args.smoke_gate,
        )
    except (OSError, ValidationFailure, KeyError, TypeError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1
    encoded = json.dumps(report, indent=2, default=str)
    print(encoded)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
