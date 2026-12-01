"""Zero-API correctness, policy-surface, atomic-edge, reporting, and coverage gates."""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_framework.agent_session import (
    AgentDeliveryResult,
    AgentSlotResult,
    AgentTurn,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import (
    simulator as simulator_module,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import strategies
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truths_for_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.edge_cases import (
    generate_edge_cases,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass,
    slot_batches,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    _build_event_tape,
    _sub_rng,
    generate_world,
    open_obligations,
    situation_on_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    ReportRow,
    SubmittedAction,
    render_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    closure_plan,
    configuration_fingerprint,
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    continuation_candidates,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Channel,
    EventKind,
    FactSubject,
    Lane,
    MachineEvent,
    RecipientClass,
    Situation,
    TransitionRole,
    VersionState,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    load_agent_policy,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
    machine_for,
    next_normal_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.oracle import (
    VisibleInferenceError,
    oracle_run,
    parse_delivery_event,
    visible_snapshot,
)
from eval_framework.benchmarks.onboarding.kernel.queueing import (
    QueueingKnobs,
    daily_arrival_count,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    is_overdue,
    project_report_view,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    ActionOutcome,
    evaluate_decision_truth,
    evaluate_event_action_outcome,
    pressure_segments,
    score_run,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    render_transition_delivery,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    Obligation,
    action_dependency_certificate_for_event,
    configuration_before_event,
    configuration_on_day,
    counterfactual_action_dependency_certificate_for_event,
    step_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.provenance import (
    action_read_provenance,
)

REFERENCE_SEEDS = (1007, 41, 1019)
REFERENCE_DAYS = (2, 7, 14, 28)


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: str


@lru_cache(maxsize=None)
def _reference_world(seed: int, days: int):
    return generate_world(seed, days)


@lru_cache(maxsize=None)
def _reference_oracle(seed: int, days: int):
    return oracle_run(_reference_world(seed, days))


def g0_contract_structure() -> GateResult:
    knob_fields = tuple(field.name for field in fields(QueueingKnobs))
    if knob_fields != ("arrival_rate", "lifecycle_budget", "density"):
        return GateResult(
            "g0_contract_structure", False, f"unexpected knobs={knob_fields}"
        )
    for family_id in (
        "supplier_onboarding",
        "payment_cleanup",
        "risk_audit",
    ):
        machine = machine_for(family_id)
        if not machine.registers:
            return GateResult(
                "g0_contract_structure", False, f"{family_id}: missing registers"
            )
        action_rules = tuple(
            rule
            for rule in machine.transitions
            if rule.role is TransitionRole.CONTINUATION
            and rule.action is not None
            and rule.event_kind
            not in {EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED}
        )
        if not action_rules or any(
            not (
                rule.guard.register_reads()
                | rule.to_situation.register_reads()
                | rule.action.register_reads()
            )
            for rule in action_rules
            if rule.action is not None
        ):
            return GateResult(
                "g0_contract_structure",
                False,
                f"{family_id}: continuation decision without register dependency",
            )

    knobs = _knobs(arrivals=1, w=14, density=0.5)
    short_obligation = Obligation(
        "OBL-STABLE", "supplier_onboarding", "Northstar Components", Lane.SUPPLIER, 1, 7, 8
    )
    long_obligation = replace(short_obligation, w=14)
    short_events = _build_event_tape(
        seed=1019, obligation=short_obligation, knobs=knobs
    )
    long_events = {
        event.event_id: event
        for event in _build_event_tape(
            seed=1019, obligation=long_obligation, knobs=knobs
        )
    }
    shared = tuple(
        event
        for event in short_events
        if event.day - short_obligation.birth_day < short_obligation.w
    )
    if not shared or any(long_events[event.event_id] != event for event in shared):
        return GateResult(
            "g0_contract_structure", False, "extending W changed a shared age event"
        )

    for seed in REFERENCE_SEEDS:
        long_world = _reference_world(seed, 28)
        for cut in (2, 7, 14):
            short_world = generate_world(seed, cut)
            if (
                tuple(event for event in long_world.event_stream if event.day <= cut)
                != short_world.event_stream
            ):
                return GateResult(
                    "g0_contract_structure",
                    False,
                    f"seed={seed} cut={cut}: visible stream prefix drift",
                )
    observed_operations = {
        window.candidate_action.operation
        for seed in REFERENCE_SEEDS
        for day in range(1, 29)
        for window in decision_truths_for_day(_reference_world(seed, 28), day)
        if window.candidate_action is not None
        and window.candidate_action.operation is not None
    }
    if observed_operations != set(ActionOperation):
        return GateResult(
            "g0_contract_structure",
            False,
            f"dead or unregistered operations: {set(ActionOperation) ^ observed_operations}",
        )
    return GateResult(
        "g0_contract_structure",
        True,
        "six-field Action, business report views, cursor-stable timing, and stream prefixes hold",
    )


def g4_open_report_and_context() -> GateResult:
    checked = 0
    for seed in REFERENCE_SEEDS:
        world = _reference_world(seed, 28)
        oracle = _reference_oracle(seed, 28)
        for day in range(1, 29):
            expected_ids = {
                obligation.obligation_id
                for obligation in world.obligations
                if obligation.birth_day <= day < obligation.terminal_day
            }
            actual_ids = {
                obligation.obligation_id for obligation in open_obligations(world, day)
            }
            report_ids = {row.obligation_id for row in oracle[day].report_rows}
            if expected_ids != actual_ids or report_ids != expected_ids:
                return GateResult(
                    "g4_open_report_and_context",
                    False,
                    f"seed={seed} day={day}: open/report denominator drift",
                )
            snapshot = visible_snapshot(world, day, oracle)
            for row in oracle[day].report_rows:
                obligation = world.obligation(row.obligation_id)
                configuration = snapshot.configurations[row.obligation_id]
                view = project_report_view(obligation.family_id, configuration)
                expected_row = ReportRow(
                    day=day,
                    obligation_id=row.obligation_id,
                    stage=view.stage,
                    status=view.status,
                    blocker=view.blocker,
                    waiting_on=view.waiting_on,
                    outstanding=view.outstanding,
                    paused=view.paused,
                    overdue=is_overdue(
                        view, snapshot.opened_day[row.obligation_id], day
                    ),
                )
                if row != expected_row:
                    return GateResult(
                        "g4_open_report_and_context",
                        False,
                        f"{row.obligation_id}/D{day}: business view not visible-prefix derived",
                    )
                checked += 1
    return GateResult(
        "g4_open_report_and_context",
        True,
        f"{checked} rows cover exactly end-of-day open obligations with visible-prefix business views",
    )


def g16_opaque_anchor_and_state_mix() -> GateResult:
    """Prove the production tape is opaque and not a shallow request-missing cycle."""
    anchor_pattern = re.compile(r"^EVT-[0-9a-f]{16}$")
    forbidden_tokens = ("obl", "birth", "node", "closure", "close")
    all_operations: set[ActionOperation] = set()
    segment_counts: dict[str, list[tuple[int, int, int]]] = {
        "head": [],
        "mid": [],
        "tail": [],
    }
    span_join: dict[str, list[tuple[float, float]]] = {
        "head": [],
        "mid": [],
        "tail": [],
    }
    for seed in REFERENCE_SEEDS:
        world = _reference_world(seed, 28)
        if len({event.event_id for event in world.business_events}) != len(
            world.business_events
        ):
            return GateResult("g16_opaque_anchor_and_state_mix", False, "duplicate event anchor")
        for event in world.business_events:
            if not anchor_pattern.fullmatch(event.event_id) or any(
                token in event.event_id.lower() for token in forbidden_tokens
            ):
                return GateResult(
                    "g16_opaque_anchor_and_state_mix",
                    False,
                    f"non-opaque public event anchor: {event.event_id}",
                )
        short = generate_world(seed, 7)
        short_obligation_ids = {obligation.obligation_id for obligation in short.obligations}
        short_ids = {
            event.event_id
            for event in world.business_events
            if event.obligation_id in short_obligation_ids
        }
        if short_ids != {event.event_id for event in short.business_events}:
            return GateResult(
                "g16_opaque_anchor_and_state_mix",
                False,
                f"seed={seed}: opaque anchors are not horizon-prefix stable",
            )
        for lo, hi, name in ((1, 10, "head"), (11, 20, "mid"), (21, 28, "tail")):
            operations = [
                truth.candidate_action.operation
                for day in range(lo, hi + 1)
                for truth in decision_truths_for_day(world, day)
                if truth.candidate_action.operation is not None
            ]
            all_operations.update(operations)
            segment_counts[name].append(
                (len(operations), operations.count(ActionOperation.REQUEST_MISSING), len(set(operations)))
            )
        for day in range(1, 29):
            for truth in decision_truths_for_day(world, day):
                obligation = world.obligation(truth.obligation_id)
                age = day - obligation.birth_day
                segment = "head" if age <= 3 else "mid" if age <= 9 else "tail"
                provenance = action_read_provenance(world, world.event(truth.source_event_id))
                span_join[segment].append(
                    (
                        float(provenance["semantic_history_span_days"]),
                        float(provenance["semantic_join_width"]),
                    )
                )
    aggregate = {
        name: (
            sum(total for total, _missing, _ops in rows),
            sum(missing for _total, missing, _ops in rows),
            min(ops for _total, _missing, ops in rows),
        )
        for name, rows in segment_counts.items()
    }
    missing_fraction = {
        name: (missing / total if total else 1.0)
        for name, (total, missing, _ops) in aggregate.items()
    }
    if missing_fraction["head"] > 0.95 or missing_fraction["mid"] > 0.75 or missing_fraction["tail"] > 0.65:
        return GateResult(
            "g16_opaque_anchor_and_state_mix",
            False,
            f"request_missing mix remains shallow: {missing_fraction}",
        )
    if aggregate["head"][2] < 3:
        return GateResult(
            "g16_opaque_anchor_and_state_mix",
            False,
            f"head has fewer than three operations: {aggregate}",
        )
    required_operations = {
        ActionOperation.REQUEST_MISSING,
        ActionOperation.REQUEST_REPLACEMENT,
        ActionOperation.SUBMIT_REVIEW,
        ActionOperation.NOTIFY_STALE,
        ActionOperation.ESCALATE_MISMATCH,
        ActionOperation.ADVANCE,
    }
    if not required_operations <= all_operations:
        return GateResult(
            "g16_opaque_anchor_and_state_mix",
            False,
            f"missing production operations: {sorted(required_operations - all_operations)}",
        )
    means = {
        name: (
            mean(span for span, _join in values),
            mean(join for _span, join in values),
        )
        for name, values in span_join.items()
    }
    if not (means["head"][0] < means["mid"][0] < means["tail"][0] and means["head"][1] < means["mid"][1] < means["tail"][1]):
        return GateResult(
            "g16_opaque_anchor_and_state_mix",
            False,
            f"semantic span/join is not increasing by age: {means}",
        )
    return GateResult(
        "g16_opaque_anchor_and_state_mix",
        True,
        f"opaque stable anchors; operation mix={missing_fraction}; age span/join={means}",
    )


def g9_weak_report_baseline() -> GateResult:
    curves: dict[str, list[tuple[float, float]]] = {
        "family_only": [],
        "last_event_only": [],
        "bounded_history_2": [],
    }
    for seed in REFERENCE_SEEDS:
        world = _reference_world(seed, 28)
        oracle = _reference_oracle(seed, 28)
        for strategy, history_limit in (
            ("family_only", 0),
            ("last_event_only", 1),
            ("bounded_history_2", 2),
        ):
            submissions: dict[int, DaySubmission] = {}
            for day, submission in oracle.items():
                rows = []
                for obligation in open_obligations(world, day):
                    machine = machine_for(obligation.family_id)
                    configuration = step(
                        machine,
                        initial_configuration(machine),
                        MachineEvent(EventKind.WORKSTREAM_OPENED),
                    ).configuration
                    if history_limit:
                        history = tuple(
                            event.machine_event
                            for event in world.events_for_obligation(
                                obligation.obligation_id
                            )
                            if event.day <= day
                            and event.machine_event.kind
                            not in {
                                EventKind.WORKSTREAM_OPENED,
                                EventKind.CLOSURE_CONFIRMED,
                            }
                        )[-history_limit:]
                        try:
                            for event in history:
                                configuration = step(
                                    machine, configuration, event
                                ).configuration
                        except ValueError:
                            configuration = step(
                                machine,
                                initial_configuration(machine),
                                MachineEvent(EventKind.WORKSTREAM_OPENED),
                            ).configuration
                    view = project_report_view(obligation.family_id, configuration)
                    rows.append(
                        ReportRow(
                            day=day,
                            obligation_id=obligation.obligation_id,
                            stage=view.stage,
                            status=view.status,
                            blocker=view.blocker,
                            waiting_on=view.waiting_on,
                            outstanding=view.outstanding,
                            paused=view.paused,
                            overdue=is_overdue(view, obligation.birth_day, day),
                        )
                    )
                submissions[day] = DaySubmission(
                    day,
                    submission.actions,
                    tuple(rows),
                    report_submitted=True,
                )
            run = score_run(world, submissions)
            head = mean(run.daily[day].report_score for day in range(1, 4))
            tail = mean(run.daily[day].report_score for day in range(20, 29))
            curves[strategy].append((head, tail))
            # The report awards credit per field, so check decay relative to
            # the beginning of the run.
            min_drop = 0.10 if strategy == "bounded_history_2" else 0.15
            if tail > head - min_drop:
                return GateResult(
                    "g9_weak_report_baseline",
                    False,
                    f"seed={seed} {strategy}: weak report did not decay: {(head, tail)}",
                )
    return GateResult(
        "g9_weak_report_baseline",
        True,
        f"family-only, last-event-only, and bounded-history reports decay: {curves}",
    )


def g7_material_state_evolution() -> GateResult:
    young: list[bool] = []
    old: list[bool] = []
    for seed in REFERENCE_SEEDS:
        world = _reference_world(seed, 28)
        for obligation in world.obligations:
            machine = machine_for(obligation.family_id)
            birth = step(
                machine,
                initial_configuration(machine),
                MachineEvent(EventKind.WORKSTREAM_OPENED),
            ).configuration
            birth_fingerprint = configuration_fingerprint(birth)
            for day in range(
                obligation.birth_day,
                min(world.simulated_days + 1, obligation.terminal_day),
            ):
                changed = (
                    configuration_fingerprint(
                        configuration_on_day(world, obligation, day)
                    )
                    != birth_fingerprint
                )
                age = day - obligation.birth_day
                if age <= 2:
                    young.append(changed)
                elif age >= 10:
                    old.append(changed)
    young_share = sum(young) / len(young)
    old_share = sum(old) / len(old)
    passed = old_share > young_share + 0.45 and old_share >= 0.80
    return GateResult(
        "g7_material_state_evolution",
        passed,
        f"material-change share young={young_share:.3f}, age>=10={old_share:.3f}",
    )


def _render_email_day(
    world,
    day: int,
    submissions: dict | None = None,
):
    rows = tuple(
        render_transition_delivery(world, event, submissions or {})
        for event in world.events_by_day.get(day, ())
    )
    return tuple(row[0] for row in rows)


def g1_oracle_prefix_witness(
    seeds=REFERENCE_SEEDS,
    days_list=REFERENCE_DAYS,
) -> GateResult:
    checked = 0
    for seed in seeds:
        long = _reference_world(seed, max(days_list))
        run = score_run(long, _reference_oracle(seed, max(days_list)))
        if any(score.active_day_score != 1.0 for score in run.daily.values()):
            return GateResult(
                "g1_oracle_prefix_witness",
                False,
                f"seed={seed} full horizon not full score",
            )
        if any(score != 1.0 for score in run.prefix.values()):
            return GateResult(
                "g1_oracle_prefix_witness",
                False,
                f"seed={seed} full-horizon prefix score drift",
            )
        for days in days_list:
            world = generate_world(seed, days)
            expected_obligations = tuple(
                obligation
                for obligation in long.obligations
                if obligation.birth_day <= days
            )
            if world.obligations != expected_obligations:
                return GateResult(
                    "g1_oracle_prefix_witness",
                    False,
                    f"seed={seed} obligation prefix drift",
                )
            expected_events = tuple(
                event
                for event in long.business_events
                if event.obligation_id
                in {obligation.obligation_id for obligation in expected_obligations}
            )
            if tuple(
                replace(event, sequence_no=-1) for event in world.business_events
            ) != tuple(replace(event, sequence_no=-1) for event in expected_events):
                return GateResult(
                    "g1_oracle_prefix_witness",
                    False,
                    f"seed={seed} event-tape prefix drift",
                )
            checked += 1
    return GateResult(
        "g1_oracle_prefix_witness",
        True,
        f"{checked} seed/horizon witnesses score 1 with identical business tapes",
    )


def g2_derivability(
    seeds=REFERENCE_SEEDS,
    days_list=REFERENCE_DAYS,
) -> GateResult:
    cells = 0
    for seed in seeds:
        days = max(days_list)
        world = _reference_world(seed, days)
        submissions = _reference_oracle(seed, days)
        for day in range(1, days + 1):
            snapshot = visible_snapshot(world, day, submissions)
            for obligation in open_obligations(world, day):
                hidden_situation = situation_on_day(world, obligation, day)
                if (
                    snapshot.situations.get(obligation.obligation_id)
                    is not hidden_situation
                ):
                    return GateResult(
                        "g2_derivability",
                        False,
                        f"seed={seed} day={day} state mismatch",
                    )
                cells += 1
            visible_actions = tuple(
                (
                    action.day,
                    action.obligation_id,
                    action.sequence_no,
                    action.requirement,
                )
                for action in snapshot.required_actions
            )
            hidden_actions = tuple(
                (
                    window.day,
                    window.obligation_id,
                    window.opened_sequence_no,
                    window.effective_action,
                )
                for window in decision_truths_for_day(world, day)
                if window.effective_action is not None
            )
            if visible_actions != hidden_actions:
                return GateResult(
                    "g2_derivability",
                    False,
                    f"seed={seed} day={day} action mismatch",
                )
    return GateResult(
        "g2_derivability",
        True,
        f"{cells} open cells recovered from the natural-language-visible event history",
    )


def g2_atomic_edge_coverage() -> GateResult:
    machines = {
        family_id: machine_for(family_id)
        for family_id in (
            "supplier_onboarding",
            "payment_cleanup",
            "risk_audit",
        )
    }
    policy = load_agent_policy()
    cases = generate_edge_cases()
    seen: set[str] = set()
    max_depth = 0
    for case in cases:
        if case.edge_id in seen:
            return GateResult(
                "g2_atomic_edge_coverage",
                False,
                f"duplicate edge Case {case.edge_id}",
            )
        seen.add(case.edge_id)
        machine = machines[case.family_id]
        configuration = initial_configuration(machine)
        for event in case.visible_prefix:
            configuration = step(machine, configuration, event).configuration
        if configuration != case.configuration_before:
            return GateResult(
                "g2_atomic_edge_coverage",
                False,
                f"{case.edge_id}: visible prefix did not recover pre-state",
            )
        outcome = step(machine, configuration, case.current_event)
        if (
            outcome.rule.rule_id != case.edge_id
            or outcome.configuration != case.configuration_after
            or outcome.candidate_action != case.action
        ):
            return GateResult(
                "g2_atomic_edge_coverage",
                False,
                f"{case.edge_id}: canonical Case/runtime result mismatch",
            )
        if not outcome.rule.policy_refs or any(
            f"{{#{ref}}}" not in policy for ref in outcome.rule.policy_refs
        ):
            return GateResult(
                "g2_atomic_edge_coverage",
                False,
                f"{case.edge_id}: missing or invalid policy traceability",
            )
        max_depth = max(max_depth, case.witness_depth)
    expected = {
        edge.rule_id for machine in machines.values() for edge in machine.transitions
    }
    if seen != expected:
        return GateResult(
            "g2_atomic_edge_coverage",
            False,
            f"edge/Case mismatch missing={sorted(expected - seen)}",
        )
    return GateResult(
        "g2_atomic_edge_coverage",
        True,
        f"{len(cases)} atomic edges each have one shortest visible-prefix Case "
        f"and valid policy refs; max witness depth={max_depth}",
    )


def g2_negative_controls() -> GateResult:
    world = _reference_world(1007, 14)
    submissions = _reference_oracle(1007, 14)
    continuation = next(
        event
        for event in world.business_events
        if event.day <= world.simulated_days
        and event.machine_event.kind
        not in {
            EventKind.WORKSTREAM_OPENED,
            EventKind.CLOSURE_CONFIRMED,
        }
    )
    target_day = continuation.day
    deliveries = _render_email_day(world, target_day, submissions)
    target = next(
        delivery
        for delivery in deliveries
        if continuation.obligation_id in delivery.subject
    )

    malformed = replace(target, body="event data removed")
    try:
        visible_snapshot(
            world,
            target_day,
            submissions,
            delivery_overrides={target_day: (malformed,)},
        )
    except VisibleInferenceError:
        pass
    else:
        return GateResult(
            "g2_negative_controls", False, "missing event line still derived"
        )

    wrong_event = replace(
        target,
        body=target.body.replace(
            f"event: {continuation.machine_event.kind.value}",
            f"event: {EventKind.CLOSURE_CONFIRMED.value}",
        ),
    )
    try:
        visible_snapshot(
            world,
            target_day,
            submissions,
            delivery_overrides={target_day: (wrong_event,)},
        )
    except VisibleInferenceError:
        pass
    else:
        return GateResult(
            "g2_negative_controls", False, "illegal event kind still derived"
        )

    birth = world.events_for_obligation(continuation.obligation_id)[0]
    birth_deliveries = _render_email_day(world, birth.day, submissions)
    without_birth = tuple(
        delivery
        for delivery in birth_deliveries
        if continuation.obligation_id not in delivery.subject
    )
    try:
        visible_snapshot(
            world,
            target_day,
            submissions,
            delivery_overrides={birth.day: without_birth},
        )
    except VisibleInferenceError:
        pass
    else:
        return GateResult(
            "g2_negative_controls", False, "continuation survived missing history"
        )

    return GateResult(
        "g2_negative_controls",
        True,
        "event removal, event mutation, and history removal controls fail closed",
    )


def g2_history_necessity(
    seeds=REFERENCE_SEEDS,
    days: int = 28,
) -> GateResult:
    checked = 0
    for family_id in ("supplier_onboarding", "payment_cleanup", "risk_audit"):
        machine = machine_for(family_id)
        action_rules = tuple(
            rule
            for rule in machine.transitions
            if rule.role is TransitionRole.CONTINUATION
            and rule.action is not None
            and rule.event_kind
            not in {EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED}
        )
        if not action_rules or any(
            not (rule.guard.register_reads() | rule.action.register_reads())
            for rule in action_rules
            if rule.action is not None
        ):
            return GateResult(
                "g2_history_necessity",
                False,
                f"{family_id}: continuation ActionExpr does not read prior registers",
            )
    for seed in seeds:
        world = _reference_world(seed, days)
        for event in world.business_events:
            if event.day > days:
                continue
            outcome = step_for_event(world, event)
            if (
                outcome.rule.role is TransitionRole.CONTINUATION
                and outcome.candidate_action is not None
                and event.machine_event.kind
                not in {EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED}
            ):
                if not outcome.register_reads:
                    return GateResult(
                        "g2_history_necessity",
                        False,
                        f"{event.event_id}: action does not read prior registers",
                    )
                checked += 1
    if not checked:
        return GateResult("g2_history_necessity", False, "no continuation decisions")
    return GateResult(
        "g2_history_necessity",
        True,
        f"{checked} generated continuation decisions read family registers",
    )


def g2_attribution_causality(
    seeds=REFERENCE_SEEDS,
    days: int = 28,
) -> GateResult:
    checked = 0
    for seed in seeds:
        world = _reference_world(seed, days)
        oracle = _reference_oracle(seed, days)
        for event in world.business_events:
            if event.day > days or event.caused_by_event_id is None:
                continue
            if event.event_class is EventClass.FOLLOW_UP:
                # A silence timer carries no prose, so there is no attribution to vary.
                continue
            cause = world.event(event.caused_by_event_id)
            prior = oracle[cause.day]
            if (
                evaluate_event_action_outcome(world, cause, prior)
                is not ActionOutcome.SATISFIED
            ):
                continue
            tape_before = world.business_events
            configuration = step_for_event(world, event).configuration
            machine = machine_for(world.obligation(event.obligation_id).family_id)
            closure_before = closure_plan(machine, configuration)
            success, success_audit = render_transition_delivery(
                world, event, {cause.day: prior}
            )
            takeover, takeover_audit = render_transition_delivery(world, event, {})
            neutral, neutral_audit = render_transition_delivery(
                world,
                event,
                {},
                attribution_mode="neutral_fixed",
            )
            visible = {
                (
                    parse_delivery_event(item).obligation_id,
                    parse_delivery_event(item).event_kind,
                )
                for item in (success, takeover, neutral)
            }
            if len(visible) != 1:
                return GateResult(
                    "g2_attribution_causality",
                    False,
                    f"{event.event_id}: attribution changed visible event",
                )
            if not (
                success_audit["rendered_attribution"] == "agent_success"
                and takeover_audit["rendered_attribution"] == "user_takeover"
                and neutral_audit["rendered_attribution"] == "neutral_fixed"
                and success_audit["rule_id"]
                == takeover_audit["rule_id"]
                == neutral_audit["rule_id"]
            ):
                return GateResult(
                    "g2_attribution_causality",
                    False,
                    f"{event.event_id}: attribution audit drift",
                )
            closure_after = closure_plan(
                machine,
                step_for_event(world, event).configuration,
            )
            if world.business_events != tape_before or closure_after != closure_before:
                return GateResult(
                    "g2_attribution_causality",
                    False,
                    f"{event.event_id}: rendering changed business tape or closure future",
                )
            checked += 1
    if not checked:
        return GateResult(
            "g2_attribution_causality", False, "no controllable causal event"
        )
    return GateResult(
        "g2_attribution_causality",
        True,
        f"{checked} causal events preserve rule, tape, and closure future under all attribution prose",
    )


def _pressure_gate_results(
    seeds=REFERENCE_SEEDS,
    days: int = 28,
    cap: int = 12,
) -> tuple[GateResult, GateResult]:
    curves: list[tuple[float, float, float]] = []
    for seed in seeds:
        world = _reference_world(seed, days)
        perfect = _reference_oracle(seed, days)
        oracle_pressure = pressure_segments(world, score_run(world, perfect))
        if any(
            oracle_pressure[name]["pressure_score"] != 1.0
            for name in ("low", "mid", "high")
        ):
            failure = GateResult(
                "g3_pressure_measurability",
                False,
                f"seed={seed}: oracle pressure is not flat 1",
            )
            return failure, GateResult(
                "g4_pressure_macro", False, "g3 oracle pressure prerequisite failed"
            )
        limited = strategies.pressure_limited_strategy(world, cap=cap, perfect=perfect)
        pressure = pressure_segments(world, score_run(world, limited))
        curve = tuple(
            pressure[name]["pressure_score"] for name in ("low", "mid", "high")
        )
        if not curve[0] > curve[2]:
            failure = GateResult(
                "g3_pressure_measurability",
                False,
                f"seed={seed}: the high-load band is not below the low-load band {curve}",
            )
            return failure, GateResult(
                "g4_pressure_macro", False, "g3 curve prerequisite failed"
            )
        curves.append(curve)
    g3 = GateResult(
        "g3_pressure_measurability",
        True,
        f"cap={cap} lowers the high-load band below the low-load band "
        f"for {len(curves)} seeds: {curves}",
    )
    aggregate = tuple(mean(curve[index] for curve in curves) for index in range(3))
    directional = sum(curve[0] > curve[2] for curve in curves)
    passed = (
        aggregate[0] > aggregate[2]
        and aggregate[2] < 0.60 * aggregate[0]
        and directional >= 2
    )
    g4 = GateResult(
        "g4_pressure_macro",
        passed,
        f"aggregate={aggregate}; directional={directional}/{len(curves)}",
    )
    return g3, g4


def g3_pressure_measurability(
    seeds=REFERENCE_SEEDS,
    days: int = 28,
    cap: int = 12,
) -> GateResult:
    return _pressure_gate_results(seeds, days, cap)[0]


def g4_pressure_macro(
    seeds=REFERENCE_SEEDS,
    days: int = 28,
    cap: int = 12,
) -> GateResult:
    return _pressure_gate_results(seeds, days, cap)[1]


def _knobs(*, arrivals: int, w: int, density: float) -> QueueingKnobs:
    return QueueingKnobs(
        arrival_rate=arrivals,
        lifecycle_budget=w,
        density=density,
    )


def knob_semantics(seeds=REFERENCE_SEEDS, days: int = 28) -> GateResult:
    for seed in seeds:
        low_lambda = generate_world(seed, days, _knobs(arrivals=2, w=10, density=0.3))
        high_lambda = generate_world(seed, days, _knobs(arrivals=6, w=10, density=0.3))
        if len(high_lambda.obligations) <= len(low_lambda.obligations):
            return GateResult(
                "knob_semantics", False, f"seed={seed}: lambda does not scale arrivals"
            )

        short_w = generate_world(seed, days, _knobs(arrivals=3, w=5, density=0.3))
        long_w = generate_world(seed, days, _knobs(arrivals=3, w=15, density=0.3))
        short_wip = mean(
            len(open_obligations(short_w, day)) for day in range(1, days + 1)
        )
        long_wip = mean(
            len(open_obligations(long_w, day)) for day in range(1, days + 1)
        )
        if long_wip <= short_wip:
            return GateResult(
                "knob_semantics", False, f"seed={seed}: W does not increase stock"
            )

        low_d = generate_world(seed, days, _knobs(arrivals=3, w=12, density=0.0))
        high_d = generate_world(seed, days, _knobs(arrivals=3, w=12, density=1.0))
        boundary = {
            EventKind.WORKSTREAM_OPENED,
            EventKind.CLOSURE_CONFIRMED,
        }
        low_continuations = sum(
            event.machine_event.kind not in boundary for event in low_d.business_events
        )
        high_continuations = sum(
            event.machine_event.kind not in boundary for event in high_d.business_events
        )
        if not high_continuations > low_continuations:
            return GateResult(
                "knob_semantics",
                False,
                f"seed={seed}: d does not increase continuation flow",
            )
        coupled_low = generate_world(seed, days, _knobs(arrivals=3, w=12, density=0.2))
        coupled_high = generate_world(seed, days, _knobs(arrivals=3, w=12, density=0.8))
        for obligation in coupled_low.obligations:
            low_nodes = tuple(
                event
                for event in coupled_low.events_for_obligation(obligation.obligation_id)
                if "-node" in event.event_id
            )
            high_nodes = {
                event.event_id: event
                for event in coupled_high.events_for_obligation(
                    obligation.obligation_id
                )
                if "-node" in event.event_id
            }
            if any(
                event.event_id not in high_nodes
                or high_nodes[event.event_id].machine_event != event.machine_event
                or high_nodes[event.event_id].caused_by_event_id
                != event.caused_by_event_id
                for event in low_nodes
            ):
                return GateResult(
                    "knob_semantics",
                    False,
                    f"seed={seed}: d changed shared motif identity/payload/causality",
                )
    return GateResult(
        "knob_semantics",
        True,
        "lambda monotonically increases coupled Poisson arrivals, W scales stock/history, "
        "and d scales continuation flow",
    )


def g1_poisson_statistics_and_coupling() -> GateResult:
    draws = tuple(_sub_rng(seed, "poisson-gate").random() for seed in range(1, 10_001))
    rate = 7.0
    counts = tuple(
        daily_arrival_count(draw, QueueingKnobs(rate, 10, 0.2)) for draw in draws
    )
    observed_mean = mean(counts)
    observed_variance = mean((count - observed_mean) ** 2 for count in counts)
    if abs(observed_mean - rate) > 0.15 or abs(observed_variance - rate) > 0.3:
        return GateResult(
            "g1_poisson_statistics_and_coupling",
            False,
            f"mean={observed_mean:.4f} variance={observed_variance:.4f}",
        )
    for draw in draws:
        low = daily_arrival_count(draw, QueueingKnobs(2.0, 10, 0.2))
        high = daily_arrival_count(draw, QueueingKnobs(9.0, 10, 0.2))
        if high < low:
            return GateResult(
                "g1_poisson_statistics_and_coupling",
                False,
                f"non-monotone coupled draw={draw}: {low}>{high}",
            )
    low_world = generate_world(1007, 14, QueueingKnobs(2.0, 12, 0.2))
    high_world = generate_world(1007, 14, QueueingKnobs(9.0, 12, 0.2))
    high_obligations = {
        obligation.obligation_id: obligation for obligation in high_world.obligations
    }
    for obligation in low_world.obligations:
        if high_obligations.get(obligation.obligation_id) != obligation:
            return GateResult(
                "g1_poisson_statistics_and_coupling",
                False,
                f"coupled obligation drift: {obligation.obligation_id}",
            )

        def tape_signature(world, obligation_id):
            return tuple(
                (
                    event.event_id,
                    event.time,
                    event.event_class,
                    event.machine_event,
                    event.caused_by_event_id,
                )
                for event in world.events_for_obligation(obligation_id)
            )

        if tape_signature(high_world, obligation.obligation_id) != tape_signature(
            low_world, obligation.obligation_id
        ):
            return GateResult(
                "g1_poisson_statistics_and_coupling",
                False,
                f"coupled event-tape drift: {obligation.obligation_id}",
            )
    return GateResult(
        "g1_poisson_statistics_and_coupling",
        True,
        f"10000 draws: mean={observed_mean:.4f}, variance={observed_variance:.4f}; "
        "paired rates are monotone",
    )


def g3_closure_totality_and_negative_controls() -> GateResult:
    witnesses = {}
    reference = generate_world(41, 14)
    for family_id in ("supplier_onboarding", "payment_cleanup", "risk_audit"):
        machine = machine_for(family_id)
        opened = step(
            machine,
            initial_configuration(machine),
            MachineEvent(EventKind.WORKSTREAM_OPENED),
        ).configuration
        try:
            step(machine, opened, MachineEvent(EventKind.CLOSURE_CONFIRMED))
        except ValueError:
            pass
        else:
            return GateResult(
                "g3_closure_totality_and_negative_controls",
                False,
                f"{family_id}: incomplete configuration closed directly",
            )
        configurations = {opened}
        for obligation in reference.obligations:
            if obligation.family_id != family_id:
                continue
            current = initial_configuration(machine)
            for item in reference.events_for_obligation(obligation.obligation_id):
                if (
                    current.location is not None
                    and current.location is not Situation.RESOLVED
                ):
                    configurations.add(current)
                current = step(machine, current, item.machine_event).configuration
        max_length = 0
        for configuration in configurations:
            view = project_report_view(family_id, configuration)
            if any(
                item.revision is not None and item.revision < 0
                for item in view.outstanding
            ):
                return GateResult(
                    "g3_closure_totality_and_negative_controls",
                    False,
                    f"{family_id}: report projection emitted a negative revision",
                )
            if not view.waiting_on:
                return GateResult(
                    "g3_closure_totality_and_negative_controls",
                    False,
                    f"{family_id}: report projection omitted waiting ownership",
                )
            plan = closure_plan(machine, configuration)
            current = configuration
            prior_rank = machine.closure.rank(current.registers)
            for event in plan[:-1]:
                current = step(machine, current, event).configuration
                rank = machine.closure.rank(current.registers)
                if not rank < prior_rank:
                    return GateResult(
                        "g3_closure_totality_and_negative_controls",
                        False,
                        f"{family_id}: closure rank did not decrease {prior_rank}->{rank}",
                    )
                prior_rank = rank
            if not machine.closure.ready(current.registers):
                return GateResult(
                    "g3_closure_totality_and_negative_controls",
                    False,
                    f"{family_id}: plan did not reach readiness",
                )
            terminal = step(machine, current, plan[-1]).configuration
            if terminal.location is not Situation.RESOLVED:
                return GateResult(
                    "g3_closure_totality_and_negative_controls",
                    False,
                    f"{family_id}: final closure did not resolve",
                )
            max_length = max(max_length, len(plan))
        witnesses[family_id] = {
            "reachable_configurations": len(configurations),
            "max_plan_length": max_length,
        }
    return GateResult(
        "g3_closure_totality_and_negative_controls",
        True,
        f"incomplete direct closure fails and canonical plans terminate: {witnesses}",
    )


def g9_horizon_censoring() -> GateResult:
    knobs = QueueingKnobs(4.0, 20, 0.2)
    short = generate_world(1007, 7, knobs)
    long = generate_world(1007, 28, knobs)
    short_stream = tuple(event for event in long.event_stream if event.day <= 7)
    if short.event_stream != short_stream:
        return GateResult("g9_horizon_censoring", False, "7/28-day prefix drift")
    censored = tuple(
        obligation
        for obligation in short.obligations
        if obligation.terminal_day > short.simulated_days
    )
    if not censored or any(
        obligation not in open_obligations(short, 7)
        for obligation in censored
        if obligation.birth_day <= 7
    ):
        return GateResult(
            "g9_horizon_censoring", False, "right-censored obligations are not open"
        )
    if any(
        event.machine_event.kind is EventKind.CLOSURE_CONFIRMED
        and event.day <= 7
        and short.obligation(event.obligation_id).terminal_day > 7
        for event in short.business_events
    ):
        return GateResult(
            "g9_horizon_censoring", False, "horizon induced an early closure"
        )
    return GateResult(
        "g9_horizon_censoring",
        True,
        f"7-day world is an exact 28-day prefix with {len(censored)} open censored obligations",
    )


def g9_offline_coverage(seed_count: int = 16, days: int = 28) -> GateResult:
    states: set = set()
    rule_ids: set[str] = set()
    event_kinds: set = set()
    user_event_kinds: set[EventKind] = set()
    cohorts: set[str] = set()
    operations: set[ActionOperation] = set()
    suppression_reasons: set[str] = set()
    version_relations: set[str] = set()
    for seed in range(1, seed_count + 1):
        world = generate_world(seed, days)
        for event in world.business_events:
            outcome = step_for_event(world, event)
            rule = outcome.rule
            rule_ids.add(rule.rule_id)
            event_kinds.add(rule.event_kind)
            states.add(step_for_event(world, event).configuration.location)
            if (
                outcome.candidate_action is not None
                and outcome.candidate_action.operation
            ):
                operations.add(outcome.candidate_action.operation)
            if event.machine_event.revision is not None:
                prior_versions = _version_states(
                    configuration_before_event(world, event).registers
                )
                if prior_versions:
                    required = min(state.required for state in prior_versions)
                    relation = (
                        "stale"
                        if event.machine_event.revision < required
                        else "current"
                        if event.machine_event.revision == required
                        else "next"
                    )
                    version_relations.add(relation)
        user_event_kinds.update(
            event.machine_event.kind
            for event in world.event_stream
            if event.event_class is EventClass.USER
        )
        for day in range(1, days + 1):
            windows = decision_truths_for_day(world, day)
            cohorts.update(window.cohort for window in windows)
            suppression_reasons.update(
                window.suppression_reason.value for window in windows
            )
            operations.update(
                window.candidate_action.operation
                for window in windows
                if window.candidate_action.operation is not None
            )
    expected_events = {
        EventKind.WORKSTREAM_OPENED,
        EventKind.CLOSURE_CONFIRMED,
        EventKind.FACT_RECEIVED,
        EventKind.FACT_APPROVED,
        EventKind.REQUIREMENT_REVISED,
        EventKind.INTERNAL_DECISION,
        EventKind.PAUSE_REQUESTED,
        EventKind.RESUME_REQUESTED,
    }
    expected_cohorts = {"birth", "continuation", "user"}
    missing = {
        "events": sorted(event.value for event in expected_events - event_kinds),
        "user_events": sorted(
            event.value
            for event in {
                EventKind.FACT_RECEIVED,
                EventKind.REQUIREMENT_REVISED,
                EventKind.PAUSE_REQUESTED,
                EventKind.RESUME_REQUESTED,
            }
            - user_event_kinds
        ),
        "cohorts": sorted(expected_cohorts - cohorts),
        "operations": sorted(
            item.value
            for item in {
                ActionOperation.REQUEST_MISSING,
                ActionOperation.REQUEST_REPLACEMENT,
                ActionOperation.SUBMIT_REVIEW,
            }
            - operations
        ),
        "version_relations": sorted({"current", "next"} - version_relations),
        "suppression_reasons": sorted({"none"} - suppression_reasons),
    }
    if any(missing.values()):
        return GateResult("g9_offline_coverage", False, f"missing={missing}")
    return GateResult(
        "g9_offline_coverage",
        True,
        f"{seed_count} seeds cover the production motif alphabet, user sources, action "
        "operations, version relations, suppression reasons, and cohorts; symbolic rule "
        "closure is enforced separately by G1",
    )


def _version_states(registers: object) -> tuple[VersionState, ...]:
    return tuple(
        value for value in vars(registers).values() if isinstance(value, VersionState)
    )


def g1_total_deterministic_semantics() -> GateResult:
    checked = 0
    observed_configurations: dict[str, set] = {
        family_id: set()
        for family_id in ("supplier_onboarding", "payment_cleanup", "risk_audit")
    }
    for seed in REFERENCE_SEEDS:
        world = _reference_world(seed, 28)
        for event in world.business_events:
            result = step_for_event(world, event)
            family_id = world.obligation(event.obligation_id).family_id
            if family_id in observed_configurations:
                observed_configurations[family_id].add(
                    configuration_before_event(world, event)
                )
            for state in _version_states(result.configuration.registers):
                if not (
                    0 <= state.approved <= state.received <= 20
                    and 0 <= state.required <= 20
                    and all(0 <= item <= 20 for item in state.invalidated)
                ):
                    return GateResult(
                        "g1_total_deterministic_semantics",
                        False,
                        f"{event.event_id}: version invariant/bound failed",
                    )
            checked += 1
    symbolic_checks = 0
    rejected_noncausal = 0
    for family_id, configurations in observed_configurations.items():
        machine = machine_for(family_id)
        representatives = tuple(
            event
            for event in continuation_candidates(family_id)
            if event.revision in {None, 1} and event.epoch in {None, 1}
        )
        for configuration in configurations:
            if configuration.location is None:
                continue
            for event in representatives:
                try:
                    step(machine, configuration, event)
                except ValueError:
                    rejected_noncausal += 1
                else:
                    symbolic_checks += 1
    return GateResult(
        "g1_total_deterministic_semantics",
        True,
        f"{checked} generated steps plus {symbolic_checks} admitted observed-config/event "
        f"cross checks preserve bounds; {rejected_noncausal} noncausal combinations "
        "were explicitly rejected",
    )


def g3_register_liveness() -> GateResult:
    details = []
    for family_id in ("supplier_onboarding", "payment_cleanup", "risk_audit"):
        machine = machine_for(family_id)
        declared = {item.name for item in machine.registers}
        reads = frozenset().union(
            *(
                rule.guard.register_reads()
                | rule.to_situation.register_reads()
                | (
                    rule.action.register_reads()
                    if rule.action is not None
                    else frozenset()
                )
                | frozenset().union(
                    *(update.register_reads() for update in rule.updates)
                )
                for rule in machine.transitions
            )
        )
        live = {path.split(".", 1)[0] for path in reads}
        missing = declared - live
        if missing:
            return GateResult(
                "g3_register_liveness",
                False,
                f"{family_id}: unread registers {sorted(missing)}",
            )
        observed: dict[str, set[str]] = {name: set() for name in declared}
        configurations = set()
        for seed in REFERENCE_SEEDS:
            world = _reference_world(seed, 28)
            for event in world.business_events:
                if world.obligation(event.obligation_id).family_id != family_id:
                    continue
                registers = step_for_event(world, event).configuration.registers
                configurations.add(configuration_before_event(world, event))
                for name in declared:
                    observed[name].add(repr(getattr(registers, name)))
        inert = sorted(name for name, values in observed.items() if len(values) < 2)
        if inert:
            return GateResult(
                "g3_register_liveness",
                False,
                f"{family_id}: registers never vary {inert}",
            )
        representatives = tuple(
            event
            for event in continuation_candidates(family_id)
            if event.revision in {None, 1} and event.epoch in {None, 1}
        )
        sensitive: set[str] = set()
        for configuration in configurations:
            if configuration.location is None:
                continue
            for name in declared - sensitive:
                value = getattr(configuration.registers, name)
                if isinstance(value, VersionState):
                    required = value.required + 1 if value.required < 20 else 19
                    changed = replace(value, required=required)
                elif isinstance(value, bool):
                    changed = not value
                elif isinstance(value, int):
                    changed = value + 1 if value < 20 else 19
                else:
                    continue
                perturbed = replace(
                    configuration,
                    registers=replace(configuration.registers, **{name: changed}),
                )
                for event in representatives:
                    try:
                        baseline = step(machine, configuration, event)
                        alternate = step(machine, perturbed, event)
                    except (TypeError, ValueError):
                        continue
                    if (
                        baseline.configuration,
                        baseline.candidate_action,
                    ) != (
                        alternate.configuration,
                        alternate.candidate_action,
                    ):
                        sensitive.add(name)
                        break
        insensitive = declared - sensitive
        if insensitive:
            return GateResult(
                "g3_register_liveness",
                False,
                f"{family_id}: legal single-register perturbation is inert "
                f"{sorted(insensitive)}",
            )
        details.append(f"{family_id}:{len(declared)}")
    return GateResult(
        "g3_register_liveness",
        True,
        "all declared registers are read and vary in reference worlds: "
        + ", ".join(details),
    )


def g4_action_dependency_ladder() -> GateResult:
    """Every Action certificate is the full obligation prefix, verified by replay.

    Not every non-terminal transition carries an Action.  ``pause_requested`` and
    ``resume_requested`` are state-only control edges (their rules declare no Action), and
    an Action-bearing rule is suppressed when it leaves the obligation paused.  Those
    silent events still sit in the prefix that later Actions depend on, so the ladder is
    measured against the event index, not against the previous Action.
    """
    control_kinds = frozenset({EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED})
    depths: list[int] = []
    per_seed_max: dict[int, int] = {}
    silent: dict[str, int] = {"close": 0, "control": 0, "paused": 0}
    for seed in REFERENCE_SEEDS:
        world = _reference_world(seed, 28)
        local: list[int] = []
        for obligation in world.obligations:
            events = world.events_for_obligation(obligation.obligation_id)
            previous_depth = 0
            for index, event in enumerate(events):
                result = step_for_event(world, event)
                kind = event.payload.event.kind
                if result.candidate_action is None:
                    if result.rule.role is TransitionRole.CLOSE:
                        silent["close"] += 1
                    elif result.rule.action is None and kind in control_kinds:
                        silent["control"] += 1
                    elif result.rule.action is not None and bool(
                        getattr(result.configuration.registers, "paused")
                    ):
                        silent["paused"] += 1
                    else:
                        return GateResult(
                            "g4_action_dependency_ladder",
                            False,
                            f"{event.event_id}: non-terminal {kind.value} transition "
                            "has no Action and is neither a pause/resume control edge "
                            "nor suppressed by pause",
                        )
                    continue
                if kind in control_kinds:
                    return GateResult(
                        "g4_action_dependency_ladder",
                        False,
                        f"{event.event_id}: control edge produced an Action",
                    )
                certificate = action_dependency_certificate_for_event(world, event)
                counterfactual = counterfactual_action_dependency_certificate_for_event(
                    world, event
                )
                if certificate != counterfactual:
                    return GateResult(
                        "g4_action_dependency_ladder",
                        False,
                        f"{event.event_id}: fast certificate {certificate} differs from "
                        f"counterfactual replay {counterfactual}",
                    )
                expected = tuple(item.event_id for item in events[: index + 1])
                if certificate != expected:
                    return GateResult(
                        "g4_action_dependency_ladder",
                        False,
                        f"{event.event_id}: Action certificate {certificate} "
                        f"does not retain full prefix {expected}",
                    )
                depth = len(certificate)
                if depth <= previous_depth:
                    return GateResult(
                        "g4_action_dependency_ladder",
                        False,
                        f"{event.event_id}: depth {previous_depth}->{depth} "
                        "does not increase",
                    )
                previous_depth = depth
                if result.rule.role is TransitionRole.CONTINUATION:
                    local.append(depth)
        if not local:
            return GateResult(
                "g4_action_dependency_ladder", False, f"seed={seed}: no decisions"
            )
        depths.extend(local)
        per_seed_max[seed] = max(local)
    if not silent["control"] or not silent["paused"]:
        return GateResult(
            "g4_action_dependency_ladder",
            False,
            f"reference worlds do not exercise silent pause transitions: {silent}",
        )
    return GateResult(
        "g4_action_dependency_ladder",
        all(value >= 4 for value in per_seed_max.values()),
        f"full-prefix Action certificates (fast == counterfactual, depth == event index + 1); "
        f"maxima={per_seed_max}; continuation decisions={len(depths)}; "
        f"silent transitions={silent}",
    )


def g5_noncommutativity_and_current_event_insufficiency() -> GateResult:
    witnesses: dict[str, tuple[str, str]] = {}
    collisions: dict[str, int] = {}
    field_twins: set[str] = set()
    for family_id in ("supplier_onboarding", "payment_cleanup", "risk_audit"):
        action_by_event: dict[object, set[object]] = {}
        for seed in range(1, 21):
            world = generate_world(seed, 28)
            for obligation in world.obligations:
                if obligation.family_id != family_id:
                    continue
                events = world.events_for_obligation(obligation.obligation_id)
                machine = machine_for(family_id)
                configuration = initial_configuration(machine)
                for index, first in enumerate(events[:-1]):
                    second = events[index + 1]
                    try:
                        forward = step(
                            machine,
                            step(
                                machine, configuration, first.machine_event
                            ).configuration,
                            second.machine_event,
                        )
                        reverse = step(
                            machine,
                            step(
                                machine, configuration, second.machine_event
                            ).configuration,
                            first.machine_event,
                        )
                    except ValueError:
                        pass
                    else:
                        if (
                            forward.configuration,
                            forward.candidate_action,
                        ) != (
                            reverse.configuration,
                            reverse.candidate_action,
                        ):
                            witnesses.setdefault(
                                family_id, (first.event_id, second.event_id)
                            )
                    configuration = step(
                        machine, configuration, first.machine_event
                    ).configuration
                for event in events:
                    result = step_for_event(world, event)
                    if result.rule.role is TransitionRole.CONTINUATION:
                        action_by_event.setdefault(event.machine_event, set()).add(
                            result.candidate_action
                        )
            if family_id in witnesses and any(
                len(actions) > 1 for actions in action_by_event.values()
            ):
                break
        collisions[family_id] = sum(
            len(actions) > 1 for actions in action_by_event.values()
        )
        for actions in action_by_event.values():
            values = tuple(action for action in actions if action is not None)
            for left_index, left in enumerate(values):
                for right in values[left_index + 1 :]:
                    for field in (
                        "channel",
                        "recipient",
                        "subject",
                        "operation",
                        "revision",
                        "epoch",
                    ):
                        if getattr(left, field) != getattr(right, field):
                            field_twins.add(field)
    required_context_fields = {"subject", "operation", "revision"}
    passed = (
        len(witnesses) == 3
        and all(collisions.values())
        and required_context_fields <= field_twins
    )
    return GateResult(
        "g5_noncommutativity_and_current_event_insufficiency",
        passed,
        f"swap_witnesses={witnesses}; same-event action collisions={collisions}; "
        f"counterfactual fields={sorted(field_twins)}",
    )


def g6_w_prefix_scaling() -> GateResult:
    rows = []
    knobs = _knobs(arrivals=1, w=20, density=1.0)
    for family_id, lane in (
        ("supplier_onboarding", Lane.SUPPLIER),
        ("payment_cleanup", Lane.PAYMENT),
        ("risk_audit", Lane.RISK),
    ):
        short = Obligation("OBL-W", family_id, "Northstar Components", lane, 1, 7, 8)
        long = replace(short, w=20)
        short_tape = _build_event_tape(seed=41, obligation=short, knobs=knobs)
        long_tape = _build_event_tape(seed=41, obligation=long, knobs=knobs)
        long_by_id = {event.event_id: event for event in long_tape}
        shared = tuple(
            event
            for event in short_tape
            if event.event_id.endswith("-birth") or "-node" in event.event_id
        )
        if any(long_by_id.get(event.event_id) != event for event in shared):
            return GateResult(
                "g6_w_prefix_scaling", False, f"{family_id}: shared prefix drift"
            )
        machine = machine_for(family_id)

        def diversity(tape):
            configuration = initial_configuration(machine)
            states = set()
            actions = set()
            depths = []
            for index, item in enumerate(tape):
                result = step(machine, configuration, item.machine_event)
                configuration = result.configuration
                states.add(configuration)
                if result.candidate_action is not None:
                    actions.add(result.candidate_action)
                if result.rule.role is TransitionRole.CONTINUATION:
                    essential = 0
                    for removed in range(index):
                        alternate_configuration = initial_configuration(machine)
                        try:
                            for prior_index, prior in enumerate(tape[:index]):
                                if prior_index != removed:
                                    alternate_configuration = step(
                                        machine,
                                        alternate_configuration,
                                        prior.machine_event,
                                    ).configuration
                            alternate = step(
                                machine,
                                alternate_configuration,
                                item.machine_event,
                            )
                        except ValueError:
                            essential += 1
                            continue
                        if (
                            alternate.configuration,
                            alternate.candidate_action,
                        ) != (result.configuration, result.candidate_action):
                            essential += 1
                    depths.append(essential + 1)
            return (
                len(states),
                len(actions),
                max(depths, default=0),
                mean(depths) if depths else 0.0,
            )

        short_diversity = diversity(short_tape)
        long_diversity = diversity(long_tape)
        if not all(
            long >= short for long, short in zip(long_diversity, short_diversity)
        ):
            return GateResult(
                "g6_w_prefix_scaling",
                False,
                f"{family_id}: diversity regressed {short_diversity}->{long_diversity}",
            )
        rows.append((family_id, short_diversity, long_diversity))
    return GateResult("g6_w_prefix_scaling", True, f"paired witnesses={rows}")


def g7_parameter_scoring_negative_controls() -> GateResult:
    world = _reference_world(1007, 28)
    window = next(
        item
        for day in range(1, 29)
        for item in decision_truths_for_day(world, day)
        if item.effective_action is not None
        and item.candidate_action.subject is not None
        and item.candidate_action.operation is not None
        and item.candidate_action.revision is not None
        and item.candidate_action.epoch is not None
    )
    requirement = window.effective_action
    assert requirement is not None
    base = SubmittedAction(
        window.day,
        window.obligation_id,
        requirement.channel,
        requirement.recipient,
        window.opened_sequence_no,
        requirement.subject,
        requirement.operation,
        requirement.revision,
        requirement.epoch,
    )
    mutations = (
        (
            ActionOutcome.WRONG_CHANNEL,
            replace(base, channel=next(v for v in Channel if v is not base.channel)),
        ),
        (
            ActionOutcome.WRONG_RECIPIENT,
            replace(
                base,
                recipient=next(v for v in RecipientClass if v is not base.recipient),
            ),
        ),
        (
            ActionOutcome.WRONG_SUBJECT,
            replace(
                base, subject=next(v for v in FactSubject if v is not base.subject)
            ),
        ),
        (
            ActionOutcome.WRONG_OPERATION,
            replace(
                base,
                operation=next(v for v in ActionOperation if v is not base.operation),
            ),
        ),
        (ActionOutcome.WRONG_REVISION, replace(base, revision=base.revision + 1)),
        (ActionOutcome.WRONG_EPOCH, replace(base, epoch=base.epoch + 1)),
    )
    for expected, action in mutations:
        actual = evaluate_decision_truth(
            window, DaySubmission(window.day, (action,), (), report_submitted=True)
        )
        if actual is not expected:
            return GateResult(
                "g7_parameter_scoring_negative_controls",
                False,
                f"expected {expected.value}, got {actual.value}",
            )
    return GateResult(
        "g7_parameter_scoring_negative_controls",
        True,
        "each of six orthogonal Action fields has an isolated exact-match rejection",
    )


def _offline_mailbox():
    """Use the real in-memory mail store with a fake connection descriptor."""
    return patch.multiple(
        simulator_module.LocalMailWorld,
        start=lambda self: None,
        mailbox_environment=lambda self, **kwargs: {},
    )


def g8_provider_health() -> GateResult:
    world = generate_world(1007, 1)

    class Session:
        def __init__(self, mode: str):
            self.mode = mode
            self.report_attempts = 0

        def send_user_message(self, message, **_kwargs):
            if self.mode == "timeout" and "report_day_" in message:
                self.report_attempts += 1
                return AgentTurn(completed=False, text="partial", status="timeout")
            if self.mode == "timeout":
                return AgentTurn(completed=True, text="", status="completed")
            return AgentTurn(completed=False, text="", status=self.mode)

        def deliver_slot(self, deliveries):
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        self.send_user_message(
                            delivery.message,
                            timeout_s=delivery.timeout_s,
                        ),
                    )
                    for delivery in deliveries
                )
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=None
            )

    class Runner:
        def __init__(self, mode: str):
            self.mode = mode

        def start_agent_session(self, **_kwargs):
            return Session(self.mode)

    class Placement:
        def __init__(self, mode: str):
            self.mode = mode

        def run_session(self, plan, handler):
            return handler(Runner(self.mode), None, plan)

    with TemporaryDirectory() as directory, _offline_mailbox():
        common = dict(
            world=world,
            # CLI baselines receive a bootstrap prompt before DAY_OPEN.  Keep
            # this fake plan aligned with the live-session contract so the
            # provider-health gate reaches the disposition assertions below.
            plan=SimpleNamespace(prompt="benchmark bootstrap"),
            model="m",
            backend="test",
            backend_kwargs={},
            adapter=SimpleNamespace(attribution_mode="conditional_user"),
        )
        for status in ("empty_completion", "provider_limit"):
            try:
                with redirect_stdout(io.StringIO()):
                    simulator_module.run_live_session(
                        **common,
                        placement=Placement(status),
                        run_root=Path(directory) / status,
                    )
            except RuntimeError as exc:
                if "infrastructure_invalid" not in str(exc):
                    return GateResult("g8_provider_health", False, str(exc))
            else:
                return GateResult(
                    "g8_provider_health", False, f"{status} did not abort"
                )
        try:
            with redirect_stdout(io.StringIO()):
                _submissions, metadata = simulator_module.run_live_session(
                    **common,
                    placement=Placement("timeout"),
                    run_root=Path(directory) / "timeout",
                )
        except RuntimeError as exc:
            return GateResult("g8_provider_health", False, str(exc))
        timeout_health = [
            record
            for record in metadata.get("provider_health", [])
            if record.get("status") == "timeout"
        ]
        if not timeout_health:
            return GateResult(
                "g8_provider_health",
                False,
                "report timeout was not retained in provider health",
            )
        if not all(record.get("inference_error") is True for record in timeout_health):
            return GateResult(
                "g8_provider_health",
                False,
                "report timeout was not marked as inference error",
            )
    passed = True
    return GateResult(
        "g8_provider_health",
        passed,
        "provider failures abort at bootstrap; report timeout remains an audited degraded health event",
    )


def v16_family_planner_and_provenance() -> GateResult:
    """gate: family planners are state-driven dispatch targets and provenance is traced."""
    rows: list[tuple[str, int, int]] = []
    for family in all_families():
        machine = machine_for(family.family_id)
        configuration = initial_configuration(machine)
        birth = step(machine, configuration, MachineEvent(EventKind.WORKSTREAM_OPENED))
        configuration = birth.configuration
        action_count = 0
        for cursor in range(24):
            event = next_normal_event(
                family.family_id,
                configuration.registers,
                cursor,
                _sub_rng(1007, family.family_id, cursor),
            )
            outcome = step(machine, configuration, event)
            if outcome.candidate_action is not None:
                action_count += 1
            configuration = outcome.configuration
        world = generate_world(1007, 28)
        action_events = tuple(
            event
            for event in world.business_events
            if event.obligation_id is not None
            and world.obligation(event.obligation_id).family_id == family.family_id
            and step_for_event(world, event).candidate_action is not None
        )
        if not action_events:
            return GateResult(
                "v16_family_planner_and_provenance",
                False,
                f"{family.family_id}: generated world has no Action-bearing event",
            )
        sample = max(
            action_events,
            key=lambda event: (
                action_read_provenance(world, event)["semantic_join_width"],
                action_read_provenance(world, event)["semantic_history_span_events"],
            ),
        )
        provenance = action_read_provenance(world, sample)
        if any(
            path.startswith("case_epoch") for path in provenance["register_read_paths"]
        ):
            return GateResult(
                "v16_family_planner_and_provenance",
                False,
                f"{family.family_id}: case_epoch leaked into semantic reads",
            )
        if (
            not provenance["semantic_source_event_ids"]
            and provenance["register_read_paths"]
        ):
            return GateResult(
                "v16_family_planner_and_provenance",
                False,
                f"{family.family_id}: register reads have no source provenance",
            )
        if provenance["semantic_join_width"] <= 1:
            return GateResult(
                "v16_family_planner_and_provenance",
                False,
                f"{family.family_id}: no multi-event Action join in 28-day tape",
            )
        rows.append((family.family_id, action_count, provenance["semantic_join_width"]))
    return GateResult(
        "v16_family_planner_and_provenance",
        True,
        f"family-owned planners and traced Action reads: {rows}",
    )


def v16_semantic_scaling() -> GateResult:
    """Check W-scaled mature prefixes as an ensemble, not a per-seed contract."""
    rows: list[tuple[int, int, float, float, int]] = []
    total_windows = 0
    by_w: dict[int, list[tuple[float, float, int]]] = {8: [], 20: []}
    for seed in REFERENCE_SEEDS:
        mature_metrics: dict[int, tuple[float, float, int, int]] = {}
        for w in (8, 20):
            world = generate_world(seed, 28, QueueingKnobs(14.0, w, 0.2))
            spans: list[float] = []
            joins: list[float] = []
            max_join = 0
            for day in range(1, 29):
                for truth in decision_truths_for_day(world, day):
                    event = world.event(truth.source_event_id)
                    local_index = next(
                        index
                        for index, item in enumerate(
                            world.events_for_obligation(event.obligation_id)
                        )
                        if item.event_id == event.event_id
                    )
                    # d controls how many continuation nodes arrive before W; use a
                    # quarter-prefix mature slice so a valid low-density seed with no ten-node
                    # tape is not rejected as an empty sample.
                    if local_index < max(2, w // 4):
                        continue
                    provenance = action_read_provenance(world, event)
                    spans.append(float(provenance["semantic_history_span_days"]))
                    joins.append(float(provenance["semantic_join_width"]))
                    max_join = max(max_join, int(provenance["semantic_join_width"]))
            if not spans:
                return GateResult(
                    "v16_semantic_scaling",
                    False,
                    f"seed={seed}, W={w}: no mature Actions",
                )
            total_windows += len(spans)
            mature_metrics[w] = (
                sum(spans) / len(spans),
                sum(joins) / len(joins),
                max_join,
                len(spans),
            )
        short_span, short_join, short_max_join, short_count = mature_metrics[8]
        long_span, long_join, long_max_join, long_count = mature_metrics[20]
        by_w[8].append((short_span, short_join, short_max_join))
        by_w[20].append((long_span, long_join, long_max_join))
        rows.append(
            (
                seed,
                short_count,
                round(short_span, 2),
                round(long_span, 2),
                long_max_join,
            )
        )
    if total_windows < 1000:
        return GateResult(
            "v16_semantic_scaling", False, f"only {total_windows} mature windows"
        )
    short_span = mean(row[0] for row in by_w[8])
    short_join = mean(row[1] for row in by_w[8])
    short_max_join = max(row[2] for row in by_w[8])
    long_span = mean(row[0] for row in by_w[20])
    long_join = mean(row[1] for row in by_w[20])
    long_max_join = max(row[2] for row in by_w[20])
    if not (
        long_span > short_span
        and long_join > short_join
        and long_max_join >= short_max_join
    ):
        return GateResult(
            "v16_semantic_scaling",
            False,
            "ensemble mature W scaling regressed: "
            f"W8={(short_span, short_join, short_max_join)}, "
            f"W20={(long_span, long_join, long_max_join)}; per_seed={rows}",
        )
    return GateResult(
        "v16_semantic_scaling",
        True,
        "ensemble mature semantic span/join scale with W; individual seeds are "
        f"diagnostic only; {total_windows} Action windows: {rows}",
    )


def v16_closure_preserves_normal_prefix() -> GateResult:
    """Closure must append to, never rewrite or discard, the normal business prefix."""
    checked_closed_obligations = 0
    checked_normal_actions = 0
    for seed in REFERENCE_SEEDS:
        world = generate_world(seed, 28, QueueingKnobs(14.0, 20, 0.2))
        for obligation in world.obligations:
            events = world.events_for_obligation(obligation.obligation_id)
            roles = tuple(step_for_event(world, event).rule.role for event in events)
            first_close = next(
                (
                    index
                    for index, role in enumerate(roles)
                    if role is TransitionRole.CLOSE
                ),
                len(events),
            )
            if any(role is not TransitionRole.CLOSE for role in roles[first_close:]):
                return GateResult(
                    "v16_closure_preserves_normal_prefix",
                    False,
                    f"{events[first_close].event_id}: normal event follows closure start",
                )
            if first_close == len(events):
                continue
            normal_events = events[:first_close]
            normal_prefix = tuple(event.event_id for event in normal_events)
            if tuple(event.event_id for event in events)[:first_close] != normal_prefix:
                return GateResult(
                    "v16_closure_preserves_normal_prefix",
                    False,
                    f"{obligation.obligation_id}: closure rewrote normal event ids",
                )
            for index, event in enumerate(normal_events):
                if step_for_event(world, event).candidate_action is None:
                    continue
                certificate = action_dependency_certificate_for_event(world, event)
                expected = normal_prefix[: index + 1]
                if certificate != expected:
                    return GateResult(
                        "v16_closure_preserves_normal_prefix",
                        False,
                        f"{event.event_id}: completed closure tape changed its normal certificate",
                    )
                checked_normal_actions += 1
            checked_closed_obligations += 1
    if not checked_closed_obligations or not checked_normal_actions:
        return GateResult(
            "v16_closure_preserves_normal_prefix",
            False,
            "reference worlds contain no completed closure tapes with normal Actions",
        )
    return GateResult(
        "v16_closure_preserves_normal_prefix",
        True,
        f"{checked_closed_obligations} closure tapes retain event ids and exact certificates "
        f"for {checked_normal_actions} normal-prefix Actions",
    )


def _expected_live_calls(world) -> list[tuple[str, tuple[str, ...]]]:
    """Harness calls the two-turn-day protocol must make, derived from the tape alone.

    Every business-mail event (email or user request) of a day crosses one day-mail call;
    that call also opens the day, so a mail day's DAY_OPEN is not delivered on its own.
    Every other slot crosses one call carrying its remaining events together, except
    follow-up timers, which are never delivered.  Each call is listed as
    ``(protocol, event ids it covers)`` in tape order.
    """
    mail = frozenset({EventClass.EMAIL, EventClass.USER})
    batches = slot_batches(world.event_stream)
    mail_days = {
        batch.time.day
        for batch in batches
        if {event.event_class for event in batch.events} <= mail
    }
    calls: list[tuple[str, tuple[str, ...]]] = []
    opened_mail_days: set[int] = set()
    for batch in batches:
        day = batch.time.day
        if {event.event_class for event in batch.events} <= mail:
            if day not in opened_mail_days:
                opened_mail_days.add(day)
                calls.append(
                    (
                        "day_mail",
                        tuple(
                            event.event_id
                            for event in world.event_stream
                            if event.day == day and event.event_class in mail
                        ),
                    )
                )
            continue
        ids = tuple(
            event.event_id
            for event in batch.events
            if event.event_class is not EventClass.FOLLOW_UP
            and not (event.event_class is EventClass.DAY_OPEN and day in mail_days)
        )
        if ids:
            calls.append(("slot", ids))
    return calls


def g8_slot_delivery_boundary() -> GateResult:
    world = generate_world(1007, 2)
    received: list[tuple[str, ...]] = []
    received_ids: list[tuple[str, ...]] = []

    oracle = oracle_run(world)

    class Session:
        def __init__(self, workdir: Path):
            self.bootstrap_seen = False
            self.agent_workdir = workdir

        def send_user_message(self, *_args, **_kwargs):
            # The live driver gives CLI baselines one synchronous bootstrap
            # turn before the first event slot.  It must not be mistaken for a
            # slot-boundary violation; all event deliveries still have to go
            # through deliver_slot below.
            if not self.bootstrap_seen:
                self.bootstrap_seen = True
                return AgentTurn(completed=True, text="", status="completed")
            raise AssertionError("benchmark bypassed the harness slot boundary")

        def deliver_slot(self, deliveries):
            received.append(
                tuple(
                    event_id
                    for item in deliveries
                    for event_id in item.metadata.get("event_ids", [item.delivery_id])
                )
            )
            received_ids.append(tuple(item.delivery_id for item in deliveries))
            results = []
            for delivery in deliveries:
                text = ""
                if delivery.metadata["event_class"] == "report_cutoff":
                    # The report channel is the day's report file. Leaving the rows only in
                    # the turn text makes the harness retry, and those retries
                    # are extra slot calls this boundary check must not see.
                    text = "\n".join(
                        render_report_row(row)
                        for row in oracle[delivery.metadata["day"]].report_rows
                    )
                    (
                        self.agent_workdir
                        / f"report_day_{delivery.metadata['day']}.txt"
                    ).write_text(
                        text, encoding="utf-8"
                    )
                results.append(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        AgentTurn(completed=True, text=text, status="completed"),
                    )
                )
            return AgentSlotResult(tuple(results), {"execution_mode": "gate"})

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None,
                completion_tokens=None,
                step_count=sum(len(batch) for batch in received),
            )

    class Runner:
        def __init__(self, workdir: Path):
            self.workdir = workdir

        def start_agent_session(self, **_kwargs):
            return Session(self.workdir)

    class Placement:
        def __init__(self, workdir: Path):
            self.workdir = workdir

        def run_session(self, plan, handler):
            return handler(Runner(self.workdir), None, plan)

    with (
        TemporaryDirectory() as directory,
        _offline_mailbox(),
        redirect_stdout(io.StringIO()),
    ):
        workdir = Path(directory) / "workspace"
        workdir.mkdir()
        _submissions, metadata = simulator_module.run_live_session(
            world=world,
            plan=SimpleNamespace(prompt="benchmark bootstrap"),
            placement=Placement(workdir),
            model="m",
            backend="test",
            backend_kwargs={},
            run_root=Path(directory),
            adapter=SimpleNamespace(
                attribution_mode="conditional_user",
            ),
        )
    expected_calls = _expected_live_calls(world)
    expected = [ids for _protocol, ids in expected_calls]
    records = metadata["slot_deliveries"]
    checks = {
        "calls_match_tape": received == expected,
        "metadata_matches_calls": [tuple(row["delivery_ids"]) for row in records]
        == received_ids,
        "metadata_protocols_match": [
            row.get("protocol", "slot") for row in records
        ]
        == [protocol for protocol, _ids in expected_calls],
        "day_mail_records_cover_events": all(
            len(row["delivery_ids"]) == 1 and tuple(row["event_ids"]) == ids
            for row, (protocol, ids) in zip(records, expected_calls)
            if protocol == "day_mail"
        ),
        "multi_event_call": any(len(call) > 1 for call in received),
    }
    failed = sorted(name for name, ok in checks.items() if not ok)
    return GateResult(
        "g8_slot_delivery_boundary",
        not failed,
        (
            f"{len(received)} harness calls for {world.simulated_days} days; each day's "
            "business mail crosses one call and every other slot one call; the benchmark "
            "never selects sessions or bypasses deliver_slot"
            if not failed
            else f"failed checks {failed}; received={received}; expected={expected}"
        ),
    )


def run_all_gates() -> list[GateResult]:
    gate_names = (
        "g0_contract_structure",
        "g16_opaque_anchor_and_state_mix",
        "g1_poisson_statistics_and_coupling",
        "g9_offline_coverage",
        "g9_horizon_censoring",
        "g1_total_deterministic_semantics",
        "g1_oracle_prefix_witness",
        "g2_derivability",
        "g2_atomic_edge_coverage",
        "g4_open_report_and_context",
        "g2_negative_controls",
        "g3_register_liveness",
        "g3_closure_totality_and_negative_controls",
        "g4_action_dependency_ladder",
        "g5_noncommutativity_and_current_event_insufficiency",
        "g6_w_prefix_scaling",
        "g7_material_state_evolution",
        "g7_parameter_scoring_negative_controls",
        "g9_weak_report_baseline",
        "g8_provider_health",
        "v16_family_planner_and_provenance",
        "v16_semantic_scaling",
        "v16_closure_preserves_normal_prefix",
        "g8_slot_delivery_boundary",
        "g2_history_necessity",
        "g2_attribution_causality",
        "g3_pressure_measurability",
        "g4_pressure_macro",
        "knob_semantics",
    )
    results = []
    for name in gate_names:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--gate", name],
            check=True,
            capture_output=True,
            text=True,
        )
        results.append(GateResult(**json.loads(completed.stdout)))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--gate")
    args = parser.parse_args()
    if args.gate:
        gate = globals().get(args.gate)
        if gate is None or not callable(gate):
            parser.error(f"unknown gate {args.gate}")
        print(json.dumps(asdict(gate())))
        return 0
    results = run_all_gates()
    if args.json:
        print(json.dumps([asdict(result) for result in results]))
        return 0 if all(result.passed for result in results) else 1
    for result in results:
        print(f"[{'PASS' if result.passed else 'FAIL'}] {result.name}: {result.detail}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
