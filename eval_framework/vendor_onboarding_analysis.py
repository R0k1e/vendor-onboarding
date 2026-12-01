"""Canonical, scorer-backed analysis facts for one Vendor Onboarding run.

The module deliberately accepts one result path and discovers telemetry only beneath that
result's directory.  It cannot combine score data from one run with token data from another.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import fields as dataclass_fields
import csv
from datetime import datetime
import hashlib
from io import StringIO
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.pricing import resolve_pricing
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truths_for_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    generate_world,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    ParseDiagnostic,
    ReportRow,
    SubmittedAction,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Blocker,
    Channel,
    EventKind,
    FactSubject,
    OutstandingCondition,
    OutstandingItem,
    RecipientClass,
    Situation,
    Status,
    WaitingParty,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    agent_policy_sha256,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    family_motif_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    CONTRACT_VERSION,
)
from eval_framework.benchmarks.onboarding.kernel.queueing import QueueingKnobs
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    ActionOutcome,
    evaluate_decision_truth,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    action_dependency_certificate_for_event,
    semantic_action_dependency_certificate_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.provenance import (
    action_read_provenance,
)
from eval_framework.agent_telemetry import dedupe_telemetry_rows
from eval_framework.token_trajectory import read_jsonl
from eval_framework.runtime.observability import atomic_write_text

_SUCCESS = {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}


def _run_accounting(
    token_rows: list[dict[str, Any]], *, telemetry_complete: bool, model: str | None
) -> dict[str, Any]:
    """Summarize persisted token history without borrowing another run's data."""
    token_rows = dedupe_telemetry_rows(token_rows)
    input_tokens = sum(int(row.get("input_tokens") or 0) for row in token_rows)
    cached_tokens = sum(
        int(row.get("cached_input_tokens") or 0) for row in token_rows
    )
    output_tokens = sum(int(row.get("output_tokens") or 0) for row in token_rows)
    uncached_tokens = max(0, input_tokens - cached_tokens)
    pricing = resolve_pricing(model)
    observed = []
    for row in token_rows:
        value = row.get("observed_at")
        if not value:
            continue
        try:
            observed.append(datetime.fromisoformat(str(value).replace("Z", "+00:00")))
        except ValueError:
            continue
    elapsed = (max(observed) - min(observed)).total_seconds() if len(observed) >= 2 else None
    return {
        "input_tokens": input_tokens,
        "uncached_input_tokens": uncached_tokens,
        "cached_input_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "cache_rate": cached_tokens / input_tokens if input_tokens else None,
        "estimated_cost_usd_standard_short": (
            pricing.estimate(
                uncached_input_tokens=uncached_tokens,
                cached_input_tokens=cached_tokens,
                output_tokens=output_tokens,
            )
            if pricing else None
        ),
        "complete": telemetry_complete,
        "history_first_observed_at": min(observed).isoformat() if observed else None,
        "history_last_observed_at": max(observed).isoformat() if observed else None,
        "history_span_seconds": elapsed,
        "pricing_basis": pricing.basis if pricing else None,
    }


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _knobs(raw: dict[str, Any]) -> QueueingKnobs:
    known = {field.name for field in dataclass_fields(QueueingKnobs)}
    values = {key: value for key, value in raw.items() if key in known}
    return QueueingKnobs(**values)


def _deserialize_submissions(raw: dict[str, Any]) -> dict[int, DaySubmission]:
    submissions: dict[int, DaySubmission] = {}
    for day_text, item in raw.items():
        day = int(day_text)
        actions = tuple(
            SubmittedAction(
                day,
                row["obligation_id"],
                Channel(row["channel"]),
                RecipientClass(row["recipient"]),
                int(row["sequence_no"]),
                FactSubject(row["subject"]) if row.get("subject") else None,
                ActionOperation(row["operation"]) if row.get("operation") else None,
                int(row["revision"]) if row.get("revision") is not None else None,
                int(row["epoch"]) if row.get("epoch") is not None else None,
                tuple(row.get("attachments") or ()),
            )
            for row in item.get("actions", ())
        )
        reports = tuple(
            ReportRow(
                day,
                row["obligation_id"],
                Situation(row["stage"]),
                Status(row["status"]),
                Blocker(row["blocker"]),
                frozenset(WaitingParty(value) for value in row["waiting_on"]),
                tuple(
                    OutstandingItem(
                        outstanding["subject"],
                        OutstandingCondition(outstanding["condition"]),
                        (
                            int(outstanding["revision"])
                            if outstanding.get("revision") is not None
                            else None
                        ),
                    )
                    for outstanding in row["outstanding"]
                ),
                bool(row["paused"]),
            )
            for row in item.get("report_rows", ())
        )
        diagnostics = tuple(
            ParseDiagnostic(
                day,
                row["surface"],
                row["reason"],
                row.get("raw", ""),
                row.get("obligation_id"),
            )
            for row in item.get("parse_diagnostics", ())
        )
        submissions[day] = DaySubmission(
            day,
            actions,
            reports,
            diagnostics,
            bool(item.get("report_submitted", False)),
        )
    return submissions


def _wilson(correct: int, total: int) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
    half /= denominator
    return max(0.0, center - half), min(1.0, center + half)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(bool(row["correct"]) for row in rows)
    low, high = _wilson(correct, len(rows))
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else None,
        "ci_low": low,
        "ci_high": high,
    }


def _dependency_shape(
    world: Any,
    event: Any,
    certificate: tuple[str, ...],
) -> dict[str, Any]:
    """Return Action register-read provenance, not certificate-derived approximations."""
    del certificate
    return action_read_provenance(world, event)


def _action_facts(
    world: Any,
    submissions: dict[int, DaySubmission],
) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for day in range(1, world.simulated_days + 1):
        submission = submissions.get(day, DaySubmission(day, (), ()))
        for truth in decision_truths_for_day(world, day):
            obligation = world.obligation(truth.obligation_id)
            event = world.event(truth.source_event_id)
            action = truth.candidate_action
            certificate = action_dependency_certificate_for_event(world, event)
            semantic_certificate = semantic_action_dependency_certificate_for_event(
                world, event
            )
            shape = _dependency_shape(world, event, semantic_certificate)
            outcome = evaluate_decision_truth(truth, submission)
            facts.append(
                {
                    "day": day,
                    "source_event_id": truth.source_event_id,
                    "obligation_id": truth.obligation_id,
                    "family": obligation.family_id,
                    "family_motif": family_motif_for_event(
                        obligation.family_id,
                        event.event_id,
                        event_kind=event.machine_event.kind,
                    ),
                    "operation": action.operation.value,
                    "channel": action.channel.value,
                    "recipient": action.recipient.value,
                    "cohort": truth.cohort,
                    "source": "user" if truth.cohort == "user" else "email",
                    "age": day - obligation.birth_day,
                    "exact_action_prefix_depth": len(certificate),
                    "exact_action_prefix_certificate": list(certificate),
                    "semantic_action_dependency_depth": len(semantic_certificate),
                    "semantic_action_dependency_certificate": list(
                        semantic_certificate
                    ),
                    **shape,
                    "semantic_cell": "|".join(
                        (
                            obligation.family_id,
                            action.channel.value,
                            action.recipient.value,
                            action.operation.value,
                        )
                    ),
                    "outcome": outcome.value,
                    "correct": outcome in _SUCCESS,
                    "phase": (
                        "closure"
                        if event.machine_event.kind is EventKind.CLOSURE_CONFIRMED
                        else "normal"
                    ),
                }
            )
    return facts


def _attempted(row: dict[str, Any]) -> bool:
    """Whether the agent sent anything for this requirement, right or wrong."""
    return row["outcome"] != "missed"


def _attempt_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate not doing the work from doing it wrong.

    A missed Action and a wrong Action both score zero, but they are different
    failures: one is the agent no longer working the queue, the other is the agent
    working it and getting it wrong. Only the second says anything about difficulty.
    """
    required = len(rows)
    attempted = sum(_attempted(row) for row in rows)
    correct = sum(bool(row["correct"]) for row in rows)
    return {
        "actions_attempted": attempted,
        "action_attempt_rate": attempted / required if required else None,
        "attempted_action_accuracy": correct / attempted if attempted else None,
    }


def _under_half_for_good(daily: list[dict[str, Any]], key: str) -> int | None:
    """First day from which ``key`` stays under one half through the end of the run."""
    since: int | None = None
    for row in daily:
        value = row.get(key)
        if value is None:
            continue
        if value < 0.5:
            since = row["day"] if since is None else since
        else:
            since = None
    return since


def _work_stopped_day(daily: list[dict[str, Any]]) -> int | None:
    """First day from which the agent attempts under half of the required Actions for good."""
    return _under_half_for_good(daily, "action_attempt_rate")


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or not denominator:
        return None
    return float(numerator) / float(denominator)


def _long_horizon_summary(
    daily: list[dict[str, Any]], facts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Run-level statistics about how the work held up over the days.

    These are counts and first-days, not explanations: what made the agent stop is a
    question for an experiment, not for one run's report.
    """
    first_drop = next(
        (
            row["day"]
            for row in daily
            if row.get("action_attempt_rate") is not None
            and row["action_attempt_rate"] < 0.5
        ),
        None,
    )
    recovered = (
        [
            row["day"]
            for row in daily
            if row["day"] > first_drop
            and row.get("action_attempt_rate") is not None
            and row["action_attempt_rate"] >= 0.5
        ]
        if first_drop is not None
        else []
    )
    follow_ups = [row for row in facts if row["operation"] == "follow_up"]
    total_tokens = sum(
        (row.get("input_tokens_delta") or 0) + (row.get("output_tokens_delta") or 0)
        for row in daily
    )
    correct = sum(bool(row["correct"]) for row in facts)
    stopped = _work_stopped_day(daily)
    before = [row for row in daily if stopped is None or row["day"] < stopped]
    after = [row for row in daily if stopped is not None and row["day"] >= stopped]

    def tokens_per_correct(rows: list[dict[str, Any]]) -> float | None:
        days = {row["day"] for row in rows}
        return _ratio(
            sum(
                (row.get("input_tokens_delta") or 0)
                + (row.get("output_tokens_delta") or 0)
                for row in rows
            ),
            sum(bool(row["correct"]) for row in facts if row["day"] in days),
        )

    return {
        "first_day_under_half_attempted": first_drop,
        "days_recovered_after_first_drop": recovered,
        "report_degraded_day": _under_half_for_good(daily, "report_exact_rate"),
        "follow_up_required": len(follow_ups),
        "follow_up_attempted": sum(_attempted(row) for row in follow_ups),
        "follow_up_correct": sum(bool(row["correct"]) for row in follow_ups),
        "tokens_per_correct_action": _ratio(total_tokens, correct),
        "tokens_per_correct_action_before_stop": tokens_per_correct(before),
        "tokens_per_correct_action_after_stop": tokens_per_correct(after),
    }


_DAY_MAIL_RE = re.compile(r"^Business day (\d+)\.")


def _closing_statements(run_root: Path, daily: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the agent said at the end of each day's mail turn, beside what it did.

    Whether a statement claims more than was done is for a reader to judge; this only
    lays the two side by side.
    """
    by_day = {row["day"]: row for row in daily}
    statements: dict[int, str] = {}
    for path in sorted(run_root.glob("trajectory/*/turn-*.json")):
        try:
            turn = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        message = str((turn.get("request") or {}).get("message") or "")
        match = _DAY_MAIL_RE.match(message)
        if match is None:
            continue
        text = str((turn.get("response") or {}).get("text") or "").strip()
        # A turn that was retried is recorded more than once; keep the last answer.
        statements[int(match.group(1))] = text
    return [
        {
            "day": day,
            "actions_required": by_day[day]["actions_required"],
            "actions_attempted": by_day[day]["actions_attempted"],
            "action_attempt_rate": by_day[day]["action_attempt_rate"],
            "action_score": by_day[day]["action_score"],
            "closing_statement": text,
        }
        for day, text in sorted(statements.items())
        if day in by_day
    ]


def _depth_attempt_split(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in facts:
        by_depth[int(row["exact_action_prefix_depth"])].append(row)
    return [
        {
            "depth": depth,
            "actions_required": len(rows),
            "correct_actions": sum(bool(row["correct"]) for row in rows),
            **_attempt_split(rows),
        }
        for depth, rows in sorted(by_depth.items())
    ]


def _ledger_action_facts(result: dict[str, Any]) -> list[dict[str, Any]]:
    action_losses = {
        str(row["reason"]).rsplit(":", 1)[-1]: str(row["reason"])
        .split("::", 1)[-1]
        .rsplit(":", 1)[0]
        for row in result.get("lost_credit") or ()
        if row.get("axis") == "action" and ":" in str(row.get("reason"))
    }
    facts = []
    for row in result.get("decision_ledger") or ():
        action = row.get("candidate_action") or {}
        semantic = row.get("action_semantic") or {}
        event_id = str(row["source_event_id"])
        correct = row.get("correct")
        if correct is None:
            correct = event_id not in action_losses
        outcome = row.get("outcome") or action_losses.get(event_id) or "satisfied"
        obligation_id = str(row["obligation_id"])
        try:
            birth_day = int(obligation_id.split("-", 1)[1][:3])
        except (IndexError, ValueError):
            birth_day = int(row["day"])
        family = semantic.get("family") or "unavailable"
        channel = semantic.get("channel") or action.get("channel") or "unavailable"
        recipient = (
            semantic.get("recipient") or action.get("recipient") or "unavailable"
        )
        operation = (
            semantic.get("operation") or action.get("operation") or "unavailable"
        )
        family_motif = row.get("family_motif") or "unavailable"
        certificate = row.get("exact_action_prefix_certificate") or ()
        depth = row.get("exact_action_prefix_depth")
        if depth is None:
            depth = len(certificate)
        semantic_certificate = row.get("semantic_action_dependency_certificate") or ()
        semantic_depth = int(
            row.get("semantic_action_dependency_depth") or len(semantic_certificate)
        )
        facts.append(
            {
                "day": int(row["day"]),
                "source_event_id": event_id,
                "obligation_id": obligation_id,
                "family": family,
                "family_motif": family_motif,
                "operation": operation,
                "channel": channel,
                "recipient": recipient,
                "cohort": row.get("cohort") or "unavailable",
                "source": "user" if row.get("cohort") == "user" else "email",
                "age": int(row["day"]) - birth_day,
                "exact_action_prefix_depth": int(depth),
                "exact_action_prefix_certificate": list(certificate),
                "semantic_action_dependency_depth": semantic_depth,
                "semantic_action_dependency_certificate": list(semantic_certificate),
                "semantic_history_span_events": row.get("semantic_history_span_events"),
                "semantic_history_span_days": row.get("semantic_history_span_days"),
                "semantic_join_width": row.get("semantic_join_width"),
                "semantic_source_event_ids": row.get("semantic_source_event_ids"),
                "semantic_cell": "|".join((family, channel, recipient, operation)),
                "outcome": outcome,
                "correct": bool(correct),
                "phase": row.get("phase") or "normal",
            }
        )
    return facts


def _depth_analysis(
    facts: list[dict[str, Any]], *, depth_key: str = "exact_action_prefix_depth"
) -> dict[str, Any]:
    email = [row for row in facts if row["source"] == "email"]
    by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_cell: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in email:
        depth = int(row.get(depth_key) or 0)
        by_depth[depth].append(row)
        by_cell[row["semantic_cell"]][depth].append(row)
    raw = [
        {"depth": depth, **_summary(rows)} for depth, rows in sorted(by_depth.items())
    ]
    standardized = []
    for depth in sorted(by_depth):
        accuracies = [
            _summary(depths[depth])["accuracy"]
            for depths in by_cell.values()
            if depth in depths
        ]
        accuracy = mean(accuracies) if accuracies else None
        half = (
            1.96 * stdev(accuracies) / math.sqrt(len(accuracies))
            if len(accuracies) > 1
            else None
        )
        standardized.append(
            {
                "depth": depth,
                "n": len(by_depth[depth]),
                "semantic_cells": len(accuracies),
                "accuracy": accuracy,
                "ci_low": max(0.0, accuracy - half) if half is not None else None,
                "ci_high": min(1.0, accuracy + half) if half is not None else None,
                "ci_method": "semantic_cell_macro_normal_95",
            }
        )
    adjacent = []
    depths = sorted(by_depth)
    for lower, upper in zip(depths, depths[1:]):
        deltas = []
        n = 0
        for cell in by_cell.values():
            if lower not in cell or upper not in cell:
                continue
            low = _summary(cell[lower])["accuracy"]
            high = _summary(cell[upper])["accuracy"]
            deltas.append(float(high) - float(low))
            n += len(cell[lower]) + len(cell[upper])
        delta = mean(deltas) if deltas else None
        half = (
            1.96 * stdev(deltas) / math.sqrt(len(deltas)) if len(deltas) > 1 else None
        )
        adjacent.append(
            {
                "lower_depth": lower,
                "upper_depth": upper,
                "semantic_cells": len(deltas),
                "n": n,
                "accuracy_delta": delta,
                "ci_low": delta - half if half is not None else None,
                "ci_high": delta + half if half is not None else None,
            }
        )
    cells = []
    for semantic, depths_by_cell in sorted(by_cell.items()):
        family, channel, recipient, operation = semantic.split("|")
        for depth, rows in sorted(depths_by_cell.items()):
            cells.append(
                {
                    "semantic_cell": semantic,
                    "family": family,
                    "channel": channel,
                    "recipient": recipient,
                    "operation": operation,
                    "depth": depth,
                    **_summary(rows),
                }
            )
    return {
        "depth_key": depth_key,
        "raw": raw,
        "standardized": standardized,
        "adjacent": adjacent,
        "cells": cells,
    }


def _dependency_shape_analysis(facts: list[dict[str, Any]]) -> dict[str, Any]:
    cells: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in facts:
        span = row.get("semantic_history_span_days")
        joins = row.get("semantic_join_width")
        if span is None or joins is None:
            continue
        cells[(int(span), int(joins))].append(row)
    return {
        "cells": [
            {
                "span_days": span,
                "join_width": joins,
                **_summary(rows),
            }
            for (span, joins), rows in sorted(cells.items())
        ],
        "definition": {
            "span_days": "current Action sequence day minus earliest Action-read business write day",
            "join_width": "number of distinct business events contributing Action-read registers",
        },
    }
def _telemetry(
    result_root: Path,
    result: dict[str, Any],
) -> dict[str, Any]:
    days = int(result["simulated_days"])
    root = result_root / "telemetry"
    summary_path = root / "daily_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {}
    )
    token_rows = read_jsonl(root / "token_samples.jsonl")
    compactions = read_jsonl(root / "context_compactions.jsonl")
    identity = summary.get("run_identity")
    expected_identity = {
        "seed": result.get("seed"),
        "simulated_days": days,
        "backend": result.get("backend"),
        "contract_version": result.get("contract_version"),
        "agent_policy_sha256": result.get("agent_policy_sha256"),
    }
    if result.get("runtime_provenance") is not None:
        expected_identity["runtime_provenance"] = result["runtime_provenance"]
    if identity is not None and identity != expected_identity:
        raise ValueError("telemetry run identity does not match result.json")
    invalid = [
        row
        for row in (*token_rows, *compactions)
        if not 1 <= int(row.get("simulated_day") or 0) <= days
    ]
    if invalid:
        raise ValueError(
            "telemetry contains a simulated day outside the result horizon"
        )
    token_supported = bool(
        (result.get("token_telemetry") or {}).get("token_supported")
        or summary.get("token_supported")
    )
    expected_days = set(range(1, days + 1))
    observed_token_days = {
        int(row["simulated_day"])
        for row in token_rows
        if row.get("simulated_day") is not None
    }
    completeness_issues: list[str] = []
    if token_supported and observed_token_days != expected_days:
        missing = sorted(expected_days - observed_token_days)
        completeness_issues.append(
            "missing_token_days:" + ",".join(str(day) for day in missing)
        )
    declared_complete = bool(
        summary.get(
            "complete", (result.get("token_telemetry") or {}).get("complete", False)
        )
    )
    telemetry_complete = declared_complete and not completeness_issues
    return {
        "available": bool(summary or token_rows or compactions),
        "identity_verified": identity == expected_identity,
        "summary": summary,
        "tokens": token_rows,
        "compactions": compactions,
        "complete": telemetry_complete,
        "completeness_issues": completeness_issues,
        "hashes": {
            "daily_summary_sha256": _sha256(summary_path),
            "token_samples_sha256": _sha256(root / "token_samples.jsonl"),
            "context_compactions_sha256": _sha256(root / "context_compactions.jsonl"),
        },
    }


def build_run_analysis(result_path: Path) -> dict[str, Any]:
    """Build one immutable analysis package from one run's result directory."""
    result_path = result_path.resolve()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result_contract = result.get("contract_version")
    if result_contract != CONTRACT_VERSION:
        raise ValueError(
            "analysis refuses a result from another contract; "
            f"expected {CONTRACT_VERSION}, got {result_contract!r}"
        )
    days = int(result["simulated_days"])
    exact_runtime = (
        result.get("contract_version") == CONTRACT_VERSION
        and result.get("agent_policy_sha256") == agent_policy_sha256()
    )
    ledger = result.get("decision_ledger") or ()
    if ledger and (all("correct" in row for row in ledger) or not exact_runtime):
        facts = _ledger_action_facts(result)
        outcome_source = (
            "decision_ledger"
            if all("correct" in row for row in ledger)
            else "legacy_lost_credit"
        )
    else:
        knobs = _knobs(result.get("queueing_knobs") or {})
        world = generate_world(int(result["seed"]), days, knobs)
        submissions = _deserialize_submissions(result.get("submissions") or {})
        facts = _action_facts(world, submissions)
        outcome_source = "scorer_replay"
    depth_exact = _depth_analysis(facts, depth_key="exact_action_prefix_depth")
    depth_semantic = _depth_analysis(
        facts, depth_key="semantic_action_dependency_depth"
    )
    depth = dict(depth_semantic)
    depth["exact"] = depth_exact
    depth["semantic"] = depth_semantic
    dependency_shape = _dependency_shape_analysis(facts)
    telemetry = _telemetry(result_path.parent, result)
    accounting = _run_accounting(
        telemetry["tokens"], telemetry_complete=telemetry["complete"], model=result.get("model")
    )
    telemetry_by_day = {
        int(row["day"]): row for row in (telemetry["summary"].get("days") or ())
    }
    health_by_day: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in result.get("provider_health") or ():
        if isinstance(row, dict) and row.get("day") is not None:
            health_by_day[int(row["day"])].append(row)
    facts_by_day: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in facts:
        facts_by_day[int(row["day"])].append(row)
    trajectory = {
        int(row["day"]): row for row in result.get("daily_score_trajectory") or ()
    }
    births_by_day: dict[int, int] = defaultdict(int)
    for row in facts:
        if row["cohort"] == "birth":
            births_by_day[int(row["day"])] += 1
    daily = []
    prior_wip = 0
    for day in range(1, days + 1):
        score = trajectory.get(day, {})
        token = telemetry_by_day.get(day, {})
        health = health_by_day.get(day, [])
        sessions = [row.get("session_id") for row in health if row.get("session_id")]
        migrations = sum(a != b for a, b in zip(sessions, sessions[1:]))
        action_rows = facts_by_day.get(day, [])
        depths = [int(row["exact_action_prefix_depth"]) for row in action_rows]
        semantic_depths = [
            int(row.get("semantic_action_dependency_depth") or 0) for row in action_rows
        ]
        spans = [
            int(row["semantic_history_span_days"])
            for row in action_rows
            if row.get("semantic_history_span_days") is not None
        ]
        span_events = [
            int(row["semantic_history_span_events"])
            for row in action_rows
            if row.get("semantic_history_span_events") is not None
        ]
        joins = [
            int(row["semantic_join_width"])
            for row in action_rows
            if row.get("semantic_join_width") is not None
        ]
        wip = int(score.get("wip", score.get("active_count", 0)))
        births = births_by_day[day]
        closures = max(0, prior_wip + births - wip)
        daily.append(
            {
                "day": day,
                "births": births,
                "closures": closures,
                "wip": wip,
                "actions_required": int(
                    score.get("actions_required", len(action_rows))
                ),
                **_attempt_split(action_rows),
                "mean_exact_action_prefix_depth": mean(depths) if depths else None,
                "max_exact_action_prefix_depth": max(depths, default=None),
                "mean_semantic_action_dependency_depth": (
                    mean(semantic_depths) if semantic_depths else None
                ),
                "max_semantic_action_dependency_depth": max(
                    semantic_depths, default=None
                ),
                "mean_semantic_history_span_events": (
                    mean(span_events) if span_events else None
                ),
                "mean_semantic_history_span_days": mean(spans) if spans else None,
                "mean_semantic_join_width": mean(joins) if joins else None,
                "overall_score": score.get("active_day_score"),
                "action_score": score.get("action_score"),
                "report_score": score.get("report_score"),
                "report_coverage": score.get("report_coverage"),
                "report_rows_expected": score.get("report_rows_expected"),
                "report_rows_received": score.get("report_rows_received"),
                "report_rows_exact": score.get("report_rows_exact"),
                "report_field_accuracy": score.get("report_field_accuracy") or {},
                "report_retry_exhausted": day
                in (result.get("missed_report_days") or ()),
                "report_attempt_count": score.get("report_attempt_count"),
                "report_retry_count": score.get("report_retry_count"),
                "report_final_attempt": score.get("report_final_attempt"),
                "llm_calls": token.get("llm_calls", len(health)),
                "max_context_tokens": token.get("max_context_tokens"),
                "mean_context_tokens": token.get("mean_context_tokens"),
                "compaction_count": token.get("compaction_count"),
                "input_tokens_delta": token.get("input_tokens_delta"),
                "cached_input_tokens_delta": token.get("cached_input_tokens_delta"),
                "output_tokens_delta": token.get("output_tokens_delta"),
                "output_tokens_per_required_action": _ratio(
                    token.get("output_tokens_delta"), len(action_rows)
                ),
                "turn_seconds_per_required_action": _ratio(
                    sum(float(row.get("runtime_s") or 0.0) for row in health)
                    if health
                    else None,
                    len(action_rows),
                ),
                "tokens_per_correct_action": _ratio(
                    (token.get("input_tokens_delta") or 0)
                    + (token.get("output_tokens_delta") or 0)
                    if token.get("input_tokens_delta") is not None
                    else None,
                    sum(bool(row["correct"]) for row in action_rows),
                ),
                "report_exact_rate": _ratio(
                    score.get("report_rows_exact"), score.get("report_rows_expected")
                ),
                "session_migrations": migrations,
                "top_failure_reasons": score.get("top_failure_reasons") or (),
            }
        )
        prior_wip = wip
    requested_horizons = tuple(range(1, days + 1))
    cumulative_tokens = 0
    token_series_complete = True
    pareto_points = []
    for row in daily:
        token_delta = (
            row["input_tokens_delta"],
            row["output_tokens_delta"],
        )
        if any(value is None for value in token_delta):
            token_series_complete = False
        else:
            cumulative_tokens += sum(int(value) for value in token_delta)
        score_values = [
            item["overall_score"]
            for item in daily
            if item["day"] <= row["day"] and item["overall_score"] is not None
        ]
        pareto_points.append(
            {
                "day": row["day"],
                "cumulative_tokens": (
                    cumulative_tokens if token_series_complete else None
                ),
                "score": mean(score_values) if score_values else None,
                "non_dominated": None,
            }
        )
    comparable = [
        row
        for row in pareto_points
        if row["cumulative_tokens"] is not None and row["score"] is not None
    ]
    for row in comparable:
        row["non_dominated"] = not any(
            other is not row
            and other["cumulative_tokens"] <= row["cumulative_tokens"]
            and other["score"] >= row["score"]
            and (
                other["cumulative_tokens"] < row["cumulative_tokens"]
                or other["score"] > row["score"]
            )
            for other in comparable
        )
    export_manifest: dict[str, Any] = {}
    export_manifest_path = result_path.parent / "trajectory" / "manifest.json"
    if export_manifest_path.is_file():
        try:
            loaded_export_manifest = json.loads(
                export_manifest_path.read_text(encoding="utf-8")
            )
            if isinstance(loaded_export_manifest, dict):
                export_manifest = loaded_export_manifest
        except (OSError, ValueError):
            export_manifest = {}
    legacy_completed = result.get("status") in {"ok", "degraded"}
    run_completed = result.get("run_completed")
    if run_completed is None:
        run_completed = legacy_completed
    completed_through_day = result.get("completed_through_day")
    if completed_through_day is None:
        completed_through_day = days if legacy_completed else 0
    manifest = {
        "analysis_contract_version": 1,
        "run_id": result.get("run_id")
        or (
            result_path.parents[2].name
            if result_path.parent.parent.name == "run_artifacts"
            else result_path.parent.name
        ),
        "task_id": result.get("task_id"),
        "seed": result.get("seed"),
        "backend": result.get("backend"),
        "model": result.get("model"),
        "simulated_days": days,
        "status": result.get("status"),
        "run_completed": bool(run_completed),
        "completed_through_day": int(completed_through_day),
        "contract_version": result.get("contract_version"),
        "agent_policy_sha256": result.get("agent_policy_sha256"),
        "result_sha256": _sha256(result_path),
        "telemetry_contract_version": result.get("telemetry_contract_version"),
        "telemetry_identity_verified": telemetry["identity_verified"],
        "runtime_provenance": result.get("runtime_provenance"),
        "trajectory_manifest_path": "trajectory/manifest.json",
        "artifact_inventory": export_manifest.get("artifact_inventory"),
        "export_manifest_updated_at": export_manifest.get("updated_at"),
        "turn_artifact_stats": export_manifest.get("turn_artifact_stats"),
        "public_protocol_stats": export_manifest.get("public_protocol_stats"),
        "run_timing": result.get("run_timing"),
        "action_outcome_source": outcome_source,
        "runtime_contract_exact": exact_runtime,
        "telemetry_hashes": telemetry["hashes"],
    }
    analysis = {
        "manifest": manifest,
        "summary": {
            "score": result.get("score"),
            "mean_daily_action_score": result.get("mean_daily_action_score"),
            "mean_daily_report_score": result.get("mean_daily_report_score"),
            "contract_violation_rate": result.get("contract_violation_rate"),
            "actions": len(facts),
            "correct_actions": sum(bool(row["correct"]) for row in facts),
            **_attempt_split(facts),
            "work_stopped_day": _work_stopped_day(daily),
            **_long_horizon_summary(daily, facts),
            "compactions": len(telemetry["compactions"]),
            "llm_calls": result.get("inference_call_count")
            if result.get("inference_call_count") is not None
            else len(telemetry["tokens"])
            or sum(len(rows) for rows in health_by_day.values()),
            "inference_call_count": result.get("inference_call_count"),
            "agent_step_count": result.get("agent_step_count"),
            "provider_turn_count": result.get("provider_turn_count"),
            "provider_attempt_count": result.get("provider_attempt_count")
            if result.get("provider_attempt_count") is not None
            else (result.get("run_timing") or {}).get("provider_attempt_count"),
            "runtime_provenance": result.get("runtime_provenance"),
            "run_timing": result.get("run_timing"),
            "top_failure_reasons": result.get("top_failure_reasons") or (),
            "accounting": accounting,
        },
        "daily": daily,
        "actions": facts,
        "depth_attempt_split": _depth_attempt_split(facts),
        "closing_statements": _closing_statements(result_path.parent, daily),
        "depth": depth,
        "dependency_shape": dependency_shape,
        "pareto": {
            "horizons": list(requested_horizons),
            "token_definition": "cumulative_input_plus_output",
            "score_definition": "cumulative_mean_daily_overall_score",
            "cached_input_double_counted": False,
            "points": pareto_points,
        },
        "telemetry": {
            "available": telemetry["available"],
            "identity_verified": telemetry["identity_verified"],
            "summary": telemetry["summary"],
            "complete": telemetry["complete"],
            "completeness_issues": telemetry["completeness_issues"],
            "tokens": telemetry["tokens"],
            "compactions": telemetry["compactions"],
        },
    }
    from eval_framework.vendor_onboarding_extended_analysis import (
        build_extended_analysis,
    )

    analysis["extended"] = build_extended_analysis(result_path.parent, analysis)
    return analysis


def write_analysis_facts(
    analysis: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Write the stable machine-readable sidecars consumed by the HTML report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "run_report_data.json"
    daily_path = output_dir / "daily_metrics.csv"
    depth_path = output_dir / "action_depth_cells.csv"
    pareto_path = output_dir / "pareto_points.csv"
    atomic_write_text(
        data_path,
        json.dumps(analysis, indent=2, default=str) + "\n",
    )
    daily_rows = analysis["daily"]
    daily_fields = [
        key
        for key in daily_rows[0]
        if key not in {"report_field_accuracy", "top_failure_reasons"}
    ]
    daily_stream = StringIO(newline="")
    writer = csv.DictWriter(daily_stream, fieldnames=daily_fields)
    writer.writeheader()
    writer.writerows(
        {key: row.get(key) for key in daily_fields} for row in daily_rows
    )
    atomic_write_text(daily_path, daily_stream.getvalue())
    depth_rows = analysis["depth"]["cells"]
    depth_fields = [
        "semantic_cell",
        "family",
        "channel",
        "recipient",
        "operation",
        "depth",
        "n",
        "correct",
        "accuracy",
        "ci_low",
        "ci_high",
    ]
    depth_stream = StringIO(newline="")
    writer = csv.DictWriter(depth_stream, fieldnames=depth_fields)
    writer.writeheader()
    writer.writerows(
        {key: row.get(key) for key in depth_fields} for row in depth_rows
    )
    atomic_write_text(depth_path, depth_stream.getvalue())
    pareto_stream = StringIO(newline="")
    fields = ["day", "cumulative_tokens", "score", "non_dominated"]
    writer = csv.DictWriter(pareto_stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(
        {key: row.get(key) for key in fields}
        for row in analysis["pareto"]["points"]
    )
    atomic_write_text(pareto_path, pareto_stream.getvalue())
    manifest_path = output_dir / "run_manifest.json"
    atomic_write_text(
        manifest_path,
        json.dumps(analysis["manifest"], indent=2, default=str) + "\n",
    )
    return {
        "data": data_path,
        "daily": daily_path,
        "depth": depth_path,
        "pareto": pareto_path,
        "manifest": manifest_path,
    }
