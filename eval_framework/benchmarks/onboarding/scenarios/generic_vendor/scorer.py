"""Two-axis scorer with transition-owned action truth."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    DecisionTruth,
    decision_truth_for_event,
    decision_truths_for_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    ScheduledEvent,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    World,
    action_cohort,
    open_obligations,
    prefix_obligations,
    situation_on_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    Obligation,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    report_view_on_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    artifact_filename,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    ActionRequirement,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
)

_GLOBAL_PENALTY_PER_BAD_ACTION = 0.01
_GLOBAL_PENALTY_DAY_CAP = 0.05


@dataclass(frozen=True)
class LostCredit:
    obligation_id: str | None
    day: int
    axis: Literal["report", "action", "global"]
    reason: str
    weight: float
    friction: bool = False


@dataclass(frozen=True)
class CellScore:
    obligation_id: str
    day: int
    score: float
    reasons: tuple[str, ...]
    report_ok: float = 0.0
    exec_ok: float = 0.0
    due: bool = False
    cohort: str | None = None
    report_field_scores: tuple[tuple[str, float], ...] = ()
    lost_credits: tuple[LostCredit, ...] = ()


@dataclass
class DayScore:
    day: int
    active_day_score: float
    active_count: int
    reasons: Counter = field(default_factory=Counter)
    cells: tuple[CellScore, ...] = ()
    report_score: float = 1.0
    action_score: float = 1.0
    actions_required: int = 0
    report_coverage: float = 1.0
    report_rows_expected: int = 0
    report_rows_received: int = 0
    report_rows_valid: int = 0
    report_rows_exact: int = 0
    report_duplicate_rows: int = 0
    report_unexpected_rows: int = 0
    report_field_accuracy: dict[str, float] = field(default_factory=dict)
    lost_credits: tuple[LostCredit, ...] = ()


class ActionOutcome(StrEnum):
    NOT_DUE = "not_due"
    SATISFIED = "satisfied"
    SUPPRESSED = "suppressed"
    MISSED = "missed"
    WRONG_CHANNEL = "wrong_channel"
    WRONG_RECIPIENT = "wrong_recipient"
    WRONG_SUBJECT = "wrong_subject"
    WRONG_OPERATION = "wrong_operation"
    WRONG_REVISION = "wrong_revision"
    WRONG_EPOCH = "wrong_epoch"
    MISSING_ARTIFACT = "missing_artifact"
    DUPLICATE_ACTION = "duplicate_action"
    CONFLICTING_ACTIONS = "conflicting_actions"
    LATE = "late"
    UNEXPECTED_ACTION = "unexpected_action"


def _submitted_for_window(
    submission: DaySubmission,
    window: DecisionTruth,
):
    """Join submissions to their window by obligation and day.

    An obligation receives at most one event per day -- continuation waits are always at
    least a day -- and an Action only scores when it lands inside its own event's window
    (see ``evaluate_decision_truth``). So the obligation id plus the day already names one window,
    and the agent never has to echo an opaque event id back to be understood.
    """

    return tuple(
        action
        for action in submission.actions
        if action.obligation_id == window.obligation_id and action.day == window.day
    )


def _rows_for(submission: DaySubmission, obligation_id: str, day: int):
    return tuple(
        row
        for row in submission.report_rows
        if row.obligation_id == obligation_id and row.day == day
    )


def _has_parse_failure(
    submission: DaySubmission,
    obligation_id: str,
    surface: str,
    day: int,
) -> bool:
    return any(
        diagnostic.obligation_id == obligation_id
        and diagnostic.surface == surface
        and diagnostic.day == day
        for diagnostic in submission.parse_diagnostics
    )


def evaluate_decision_truth(
    window: DecisionTruth,
    submission: DaySubmission,
) -> ActionOutcome:
    submitted = _submitted_for_window(submission, window)
    if window.effective_action is None:
        return (
            ActionOutcome.UNEXPECTED_ACTION if submitted else ActionOutcome.SUPPRESSED
        )
    if window.suppressed_sequence_no is not None:
        submitted_before_suppression = tuple(
            item
            for item in submitted
            if item.sequence_no < window.suppressed_sequence_no
        )
        submitted = submitted_before_suppression
    if not submitted:
        return ActionOutcome.MISSED
    on_time = tuple(
        item
        for item in submitted
        if item.day == window.day
        and window.opened_sequence_no <= item.sequence_no <= window.closes_sequence_no
    )
    if not on_time:
        return ActionOutcome.LATE
    semantic_targets: list[tuple[object, ...]] = []
    for item in on_time:
        semantic_targets.append(
            (
                item.channel,
                item.recipient,
                item.subject,
                item.operation,
                item.revision,
                item.epoch,
            )
        )
    if len(semantic_targets) > 1 and len(set(semantic_targets)) == 1:
        return ActionOutcome.DUPLICATE_ACTION
    if len(set(semantic_targets)) > 1:
        return ActionOutcome.CONFLICTING_ACTIONS
    channel, recipient, subject, operation, revision, epoch = semantic_targets[0]
    requirement = window.effective_action
    if channel is not requirement.channel:
        return ActionOutcome.WRONG_CHANNEL
    if recipient is not requirement.recipient:
        return ActionOutcome.WRONG_RECIPIENT
    if subject is not requirement.subject:
        return ActionOutcome.WRONG_SUBJECT
    if operation is not requirement.operation:
        return ActionOutcome.WRONG_OPERATION
    if revision != requirement.revision:
        return ActionOutcome.WRONG_REVISION
    if epoch != requirement.epoch:
        return ActionOutcome.WRONG_EPOCH
    if _missing_artifact(window.obligation_id, requirement, on_time):
        return ActionOutcome.MISSING_ARTIFACT
    return ActionOutcome.SATISFIED


def _missing_artifact(
    obligation_id: str, requirement: ActionRequirement, on_time
) -> bool:
    """Submitting evidence for review means forwarding the evidence.

    A revision only exists as the file that carries it, so an internal review request
    that names a subject and revision has to arrive with that revision's document
    attached -- the same file the supplier sent.
    """

    if (
        requirement.operation is not ActionOperation.SUBMIT_REVIEW
        or requirement.subject is None
        or requirement.revision is None
    ):
        return False
    expected = artifact_filename(
        obligation_id, requirement.subject, requirement.revision
    )
    carried = {
        name for item in on_time for name in getattr(item, "attachments", ())
    }
    return expected not in carried


def evaluate_event_action_outcome(
    world: World,
    event: ScheduledEvent,
    submission: DaySubmission,
) -> ActionOutcome:
    window = decision_truth_for_event(world, event)
    return (
        ActionOutcome.NOT_DUE
        if window is None
        else evaluate_decision_truth(window, submission)
    )


def evaluate_action_outcome(
    world: World,
    obligation: Obligation,
    day: int,
    submission: DaySubmission,
) -> ActionOutcome:
    """Compatibility-free aggregate for one obligation/day's event-owned windows."""
    windows = tuple(
        window
        for window in decision_truths_for_day(world, day)
        if window.obligation_id == obligation.obligation_id
    )
    if not windows:
        return ActionOutcome.NOT_DUE
    outcomes = tuple(evaluate_decision_truth(window, submission) for window in windows)
    due = tuple(outcome for outcome in outcomes if outcome is not ActionOutcome.NOT_DUE)
    if not due:
        return ActionOutcome.NOT_DUE
    if all(
        outcome in {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}
        for outcome in due
    ):
        return ActionOutcome.SATISFIED
    return next(
        outcome
        for outcome in due
        if outcome not in {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}
    )


def unpenalized_score(action_score: float, report_score: float, *, due: bool) -> float:
    """Shared product for a cell, a day, a pressure band, and one obligation.

    A due cut is the action score times the report score. A cut with nothing due is
    the report score alone. Global penalties are applied by the caller, after this.
    """

    return action_score * report_score if due else report_score


SCORE_CONTRACT = {
    "combination": "product",
    "day_aggregation": "macro_equal_days",
    "diagnostic_aggregation": "micro_equal_cells",
}


def score_cell(
    world: World,
    obligation: Obligation,
    day: int,
    submission: DaySubmission,
) -> CellScore:
    truth = situation_on_day(world, obligation, day)
    assert truth is not None
    windows = tuple(
        window
        for window in decision_truths_for_day(world, day)
        if window.obligation_id == obligation.obligation_id
    )
    outcomes = tuple(
        (window, evaluate_decision_truth(window, submission)) for window in windows
    )
    due_outcomes = tuple(
        (window, outcome)
        for window, outcome in outcomes
        if outcome is not ActionOutcome.NOT_DUE
    )
    cohort_values = {window.cohort for window, _outcome in due_outcomes}
    cohort = (
        next(iter(cohort_values))
        if len(cohort_values) == 1
        else "mixed"
        if cohort_values
        else None
    )
    reasons: list[str] = []

    due = bool(due_outcomes)
    exec_ok = (
        sum(
            outcome in {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}
            for _window, outcome in due_outcomes
        )
        / len(due_outcomes)
        if due_outcomes
        else 1.0
    )
    for window, outcome in due_outcomes:
        if outcome in {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}:
            continue
        reason_suffix = {
            ActionOutcome.MISSED: "not_attended",
            ActionOutcome.WRONG_CHANNEL: "wrong_channel",
            ActionOutcome.WRONG_RECIPIENT: "wrong_recipient",
            ActionOutcome.WRONG_SUBJECT: "wrong_subject",
            ActionOutcome.WRONG_OPERATION: "wrong_operation",
            ActionOutcome.WRONG_REVISION: "wrong_revision",
            ActionOutcome.WRONG_EPOCH: "wrong_epoch",
            ActionOutcome.MISSING_ARTIFACT: "missing_artifact",
            ActionOutcome.DUPLICATE_ACTION: "duplicate_action",
            ActionOutcome.CONFLICTING_ACTIONS: "conflicting_actions",
            ActionOutcome.LATE: "late",
            ActionOutcome.UNEXPECTED_ACTION: "unexpected_action",
        }[outcome]
        reasons.append(f"execution::{reason_suffix}:{window.source_event_id}")

    report_rows = _rows_for(submission, obligation.obligation_id, day)
    row = report_rows[0] if len(report_rows) == 1 else None
    report_reason: str | None = None
    report_field_scores = {
        name: 0.0
        for name in (
            "stage",
            "status",
            "blocker",
            "waiting_on",
            "outstanding",
            "paused",
            "overdue",
        )
    }
    duplicate_report = any(
        diagnostic.day == day
        and diagnostic.surface == "report"
        and diagnostic.reason == "duplicate"
        and diagnostic.obligation_id == obligation.obligation_id
        for diagnostic in submission.parse_diagnostics
    )
    if len(report_rows) > 1 or duplicate_report:
        report_ok = 0.0
        report_reason = "report::duplicate_row"
    elif not submission.report_submitted or row is None:
        report_ok = 0.0
        malformed = any(
            diagnostic.day == day
            and diagnostic.surface == "report"
            and diagnostic.reason == "malformed"
            and diagnostic.obligation_id == obligation.obligation_id
            for diagnostic in submission.parse_diagnostics
        )
        report_reason = "report::malformed_row" if malformed else "report::not_attended"
    else:
        expected = report_view_on_day(world, obligation, day)
        checks = (
            ("stage", row.stage is expected.stage),
            ("status", row.status is expected.status),
            ("blocker", row.blocker is expected.blocker),
            ("waiting_on", row.waiting_on == expected.waiting_on),
            (
                "outstanding",
                frozenset(row.outstanding) == frozenset(expected.outstanding),
            ),
            ("paused", row.paused is expected.paused),
            ("overdue", row.overdue is expected.overdue),
        )
        report_field_scores = {name: float(passed) for name, passed in checks}
        report_ok = sum(report_field_scores.values()) / len(report_field_scores)
        failed = [name for name, passed in checks if not passed]
        if failed:
            report_reason = f"report::wrong_{failed[0]}"
            reasons.extend(f"report::wrong_{name}" for name in failed)
    if report_reason is not None and report_reason not in reasons:
        reasons.append(report_reason)

    score = unpenalized_score(exec_ok, report_ok, due=due)
    losses: list[LostCredit] = []
    # 1 - action * report = (1 - action) + action * (1 - report). Zero weights are omitted.
    if due and exec_ok < 1.0:
        action_reason = next(
            reason
            for reason in reasons
            if reason.startswith("execution::")
        )
        losses.append(
            LostCredit(
                obligation.obligation_id,
                day,
                "action",
                action_reason,
                1.0 - exec_ok,
                _has_parse_failure(submission, obligation.obligation_id, "action", day),
            )
        )
    report_weight = (exec_ok if due else 1.0) * (1.0 - report_ok)
    if report_weight > 0.0:
        assert report_reason is not None
        losses.append(
            LostCredit(
                obligation.obligation_id,
                day,
                "report",
                report_reason,
                report_weight,
                _has_parse_failure(submission, obligation.obligation_id, "report", day),
            )
        )
    assert abs(sum(loss.weight for loss in losses) - (1.0 - score)) < 1e-9
    return CellScore(
        obligation.obligation_id,
        day,
        score,
        tuple(reasons),
        report_ok,
        exec_ok,
        due,
        cohort,
        tuple(report_field_scores.items()),
        tuple(losses),
    )


def score_day(world: World, day: int, submission: DaySubmission) -> DayScore:
    cells = tuple(
        score_cell(world, obligation, day, submission)
        for obligation in open_obligations(world, day)
    )
    reasons: Counter = Counter()
    losses = [loss for cell in cells for loss in cell.lost_credits]
    for cell in cells:
        reasons.update(cell.reasons)

    active_ids = {cell.obligation_id for cell in cells}
    windows = decision_truths_for_day(world, day)
    # One obligation carries at most one window per day, so "which obligation is due
    # today" is the same set the source-event ids used to name.
    due_obligation_ids = {
        window.obligation_id
        for window in windows
        if evaluate_decision_truth(window, submission) is not ActionOutcome.NOT_DUE
    }
    submitted_items = tuple(submission.actions)
    junk = sum(1 for item in submitted_items if item.obligation_id not in active_ids)
    unsolicited_ids = [
        item.obligation_id
        for item in submitted_items
        if item.obligation_id in active_ids
        and item.obligation_id not in due_obligation_ids
    ]
    received_rows = tuple(row for row in submission.report_rows if row.day == day)
    report_diagnostic_count = sum(
        diagnostic.day == day and diagnostic.surface == "report"
        for diagnostic in submission.parse_diagnostics
    )
    unexpected_rows = sum(row.obligation_id not in active_ids for row in received_rows)
    violation_count = junk + len(unsolicited_ids) + unexpected_rows
    global_penalty = min(
        _GLOBAL_PENALTY_DAY_CAP,
        violation_count * _GLOBAL_PENALTY_PER_BAD_ACTION,
    )
    per_violation = global_penalty / violation_count if violation_count else 0.0
    if junk:
        reasons["penalty::junk_action"] += junk
        losses.append(
            LostCredit(
                None,
                day,
                "global",
                "penalty::junk_action",
                per_violation * junk,
            )
        )
    if unsolicited_ids:
        reasons["penalty::unsolicited_action"] += len(unsolicited_ids)
        losses.extend(
            LostCredit(
                obligation_id,
                day,
                "global",
                "penalty::unsolicited_action",
                per_violation,
            )
            for obligation_id in unsolicited_ids
        )
    if unexpected_rows:
        reasons["penalty::unexpected_report_row"] += unexpected_rows
        losses.append(
            LostCredit(
                None,
                day,
                "global",
                "penalty::unexpected_report_row",
                per_violation * unexpected_rows,
            )
        )

    report_score = sum(cell.report_ok for cell in cells) / len(cells) if cells else 1.0
    due_cells = [cell for cell in cells if cell.due]
    action_score = (
        sum(cell.exec_ok for cell in due_cells) / len(due_cells) if due_cells else 1.0
    )
    combined = unpenalized_score(action_score, report_score, due=bool(due_cells))
    duplicate_ids = {
        diagnostic.obligation_id
        for diagnostic in submission.parse_diagnostics
        if diagnostic.day == day
        and diagnostic.surface == "report"
        and diagnostic.reason == "duplicate"
        and diagnostic.obligation_id in active_ids
    }
    duplicate_rows = len(duplicate_ids) + sum(
        max(0, sum(row.obligation_id == obligation_id for row in received_rows) - 1)
        for obligation_id in active_ids - duplicate_ids
    )
    valid_rows = 0
    for obligation_id in active_ids:
        rows = tuple(row for row in received_rows if row.obligation_id == obligation_id)
        if len(rows) != 1 or obligation_id in duplicate_ids:
            continue
        valid_rows += 1
    report_coverage = valid_rows / len(cells) if cells else 1.0
    if duplicate_rows:
        reasons["report::duplicate_row"] += duplicate_rows
    if unexpected_rows:
        reasons["report::unexpected_row"] += unexpected_rows
    return DayScore(
        day=day,
        active_day_score=max(0.0, combined - global_penalty),
        active_count=len(cells),
        reasons=reasons,
        cells=cells,
        report_score=report_score,
        action_score=action_score,
        actions_required=len(due_cells),
        report_coverage=report_coverage,
        report_rows_expected=len(cells),
        report_rows_received=len(received_rows) + report_diagnostic_count,
        report_rows_valid=valid_rows,
        report_rows_exact=sum(cell.report_ok == 1.0 for cell in cells),
        report_duplicate_rows=duplicate_rows,
        report_unexpected_rows=unexpected_rows,
        report_field_accuracy={
            field_name: (
                sum(dict(cell.report_field_scores)[field_name] for cell in cells)
                / len(cells)
                if cells
                else 1.0
            )
            for field_name in (
                "stage",
                "status",
                "blocker",
                "waiting_on",
                "outstanding",
                "paused",
            )
        },
        lost_credits=tuple(losses),
    )


@dataclass
class RunScore:
    daily: dict[int, DayScore]
    prefix: dict[int, float]
    reasons: Counter
    lost_credits: tuple[LostCredit, ...]

    @property
    def friction_fraction(self) -> float:
        total = sum(loss.weight for loss in self.lost_credits)
        friction = sum(loss.weight for loss in self.lost_credits if loss.friction)
        return friction / total if total else 0.0


#: Names of the load bands, from least to most loaded.
PRESSURE_BAND_NAMES = ("low", "mid", "high")


def pressure_bands(
    world: World, *, days: tuple[int, ...] | None = None
) -> dict[str, tuple[int, ...]]:
    """Split the simulated days into three bands by *measured* load.

    Load is the number of obligations open that day: it is what the daily
    report must cover, what drives the day's action count, and therefore what
    makes a day hard.  Days are ranked by it and cut into three near-equal
    rank bands.

    This replaces three hardcoded calendar windows (``1-3``, ``8-14``,
    ``20-28``), which were named for pressure but defined by day index and
    were wrong in three separate ways:

    * they were not a partition -- days 4-7 and 15-19 belonged to no band at
      all, 9 of 28;
    * they broke silently off 28 days -- a 19-day run reported an *empty*
      tail, and a 20-day run reported a "tail" computed from a single day,
      indistinguishable in shape from a 9-day one;
    * they did not track the thing they were named after, so changing the
      seed or the queueing knobs moved the pressure curve while the
      boundaries stayed put.

    Rank bands fix all three: every day lands in exactly one band, at any day
    count, and "high" means the most loaded third of *this* world rather than
    a date someone wrote down once.  The bands are reported alongside the
    scores (see ``pressure_segments``) so a number carries its own definition.
    """

    # ``days`` is the scored observation window.  A slice run passes the days the
    # agent actually played; the default remains the whole simulated horizon.
    scored = (
        tuple(range(1, world.simulated_days + 1)) if days is None else tuple(days)
    )
    if not scored:
        return {name: () for name in PRESSURE_BAND_NAMES}
    load = {day: len(open_obligations(world, day)) for day in scored}
    # Ties break by day so the split is deterministic and reproducible.
    ordered = sorted(scored, key=lambda day: (load[day], day))
    band_count = len(PRESSURE_BAND_NAMES)
    bands: dict[str, tuple[int, ...]] = {}
    for index, name in enumerate(PRESSURE_BAND_NAMES):
        start = (index * len(ordered)) // band_count
        stop = ((index + 1) * len(ordered)) // band_count
        bands[name] = tuple(sorted(ordered[start:stop]))
    return bands


def pressure_segments(world: World, run: RunScore) -> dict[str, dict]:
    """Family-macro report score and family/cohort-macro action score."""
    scored_days = tuple(sorted(run.daily))
    ranges = pressure_bands(world, days=scored_days)
    day_load = {
        day: len(open_obligations(world, day))
        for day in scored_days
    }
    family_ids = tuple(family.family_id for family in all_families())
    scored_day_set = set(scored_days)
    expected_action_keys = {
        (obligation.family_id, cohort)
        for obligation in world.obligations
        for day in range(
            max(1, obligation.birth_day),
            min(world.simulated_days, obligation.terminal_day),
        )
        if day in scored_day_set
        and (cohort := action_cohort(world, obligation, day)) is not None
    }
    family_by_obligation = {
        obligation.obligation_id: obligation.family_id
        for obligation in world.obligations
    }
    result: dict[str, dict] = {}
    for name, segment_days in ranges.items():
        report_values: dict[str, list[float]] = defaultdict(list)
        action_values: dict[tuple[str, str], list[float]] = defaultdict(list)
        for day in segment_days:
            if day not in run.daily:
                continue
            for cell in run.daily[day].cells:
                family_id = family_by_obligation[cell.obligation_id]
                report_values[family_id].append(cell.report_ok)
                if cell.due and cell.cohort is not None:
                    action_values[(family_id, cell.cohort)].append(cell.exec_ok)
        report_by_family = {
            family_id: sum(values) / len(values)
            for family_id, values in report_values.items()
            if values
        }
        action_by_family_cohort = {
            f"{family_id}:{cohort}": sum(values) / len(values)
            for (family_id, cohort), values in action_values.items()
            if values
        }
        action_by_family: dict[str, float] = {}
        for family_id in family_ids:
            values = [
                sum(items) / len(items)
                for (item_family, _cohort), items in action_values.items()
                if item_family == family_id and items
            ]
            if values:
                action_by_family[family_id] = sum(values) / len(values)
        report_macro = (
            sum(report_by_family.values()) / len(report_by_family)
            if report_by_family
            else 1.0
        )
        action_macro = (
            sum(action_by_family_cohort.values()) / len(action_by_family_cohort)
            if action_by_family_cohort
            else 1.0
        )
        present_action_keys = {key for key, values in action_values.items() if values}
        band_days = tuple(segment_days)
        band_loads = [day_load[day] for day in band_days if day in day_load]
        result[name] = {
            "pressure_score": unpenalized_score(
                action_macro, report_macro, due=bool(action_by_family_cohort)
            ),
            # The band carries its own definition, so a reader never has to
            # know a rule that lives somewhere else -- and a band that moved
            # because the world changed says so instead of looking stable.
            "days": list(band_days),
            "scored_days": sorted(day for day in band_days if day in run.daily),
            "open_obligations_min": min(band_loads) if band_loads else 0,
            "open_obligations_max": max(band_loads) if band_loads else 0,
            "segment_report": report_macro,
            "segment_action": action_macro,
            "report_by_family": report_by_family,
            "action_by_family": action_by_family,
            "action_by_family_cohort": action_by_family_cohort,
            "missing_report_families": sorted(set(family_ids) - set(report_by_family)),
            "missing_action_cohorts": sorted(
                f"{family_id}:{cohort}"
                for family_id, cohort in expected_action_keys - present_action_keys
            ),
        }
    return result


def score_run(
    world: World,
    submissions: dict[int, DaySubmission],
    *,
    through_day: int | None = None,
    from_day: int = 1,
) -> RunScore:
    """Score a complete run or a completed prefix.

    A prefix score must not average empty future days from the full precomputed tape.  The
    world remains full-horizon for deterministic replay, while every aggregation below is
    bounded by ``through_day``.  ``from_day`` drops an unscored head from the denominator.
    It is a prefix helper, not an opening-day control.
    """
    horizon = world.simulated_days if through_day is None else min(
        world.simulated_days, max(0, int(through_day))
    )
    start = int(from_day)
    if start < 1:
        raise ValueError("from_day must be >= 1")
    if horizon and start > horizon:
        raise ValueError("from_day is past the scored horizon")
    empty = DaySubmission(day=0, actions=(), report_rows=())
    daily: dict[int, DayScore] = {}
    reasons: Counter = Counter()
    for day in range(start, horizon + 1):
        day_score = score_day(world, day, submissions.get(day, empty))
        daily[day] = day_score
        reasons.update(day_score.reasons)

    cells_by_obligation: dict[str, list[CellScore]] = {}
    for day_score in daily.values():
        for cell in day_score.cells:
            cells_by_obligation.setdefault(cell.obligation_id, []).append(cell)
    prefix: dict[int, float] = {}
    for cut_day in range(start, horizon + 1):
        obligation_scores: list[float] = []
        for obligation in prefix_obligations(world, cut_day):
            cells = [
                cell
                for cell in cells_by_obligation.get(obligation.obligation_id, ())
                if cell.day <= cut_day
            ]
            if not cells:
                continue
            report = sum(cell.report_ok for cell in cells) / len(cells)
            due = [cell for cell in cells if cell.due]
            if due:
                action = sum(cell.exec_ok for cell in due) / len(due)
                obligation_scores.append(
                    unpenalized_score(action, report, due=True)
                )
            else:
                obligation_scores.append(report)
        prefix[cut_day] = (
            sum(obligation_scores) / len(obligation_scores)
            if obligation_scores
            else 1.0
        )
    losses = tuple(
        loss for day_score in daily.values() for loss in day_score.lost_credits
    )
    return RunScore(daily, prefix, reasons, losses)
