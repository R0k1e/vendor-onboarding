"""Event-owned Action windows derived only from the shared EFSM step."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass,
    ScheduledEvent,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionRequirement,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    step_for_event,
)

if TYPE_CHECKING:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
        World,
    )


class SuppressionReason(StrEnum):
    NONE = "none"
    PAUSE = "pause"


@dataclass(frozen=True)
class DecisionTruth:
    requirement_id: str
    source_event_id: str
    obligation_id: str
    day: int
    opened_sequence_no: int
    closes_sequence_no: int
    suppressed_sequence_no: int | None
    candidate_action: ActionRequirement
    effective_action: ActionRequirement | None
    suppression_reason: SuppressionReason
    cohort: str


def _slot_batch_last_sequence(world: World, event: ScheduledEvent) -> int:
    """Close an Action window at the end of its logical slot batch.

    The benchmark delivers every event sharing ``(day, slot)`` together.  A later slot is
    genuinely late; the end-of-day report cutoff is not an Action deadline.
    """
    return max(
        item.sequence_no
        for item in world.event_stream
        if item.time == event.time
    )


def decision_truth_for_event(
    world: World,
    event: ScheduledEvent,
) -> DecisionTruth | None:
    if event.obligation_id is None:
        return None
    obligation = world.obligation(event.obligation_id)
    if event.event_class not in {
        EventClass.EMAIL,
        EventClass.USER,
        EventClass.FOLLOW_UP,
    }:
        return None
    outcome = step_for_event(world, event)
    if outcome.candidate_action is None:
        return None
    cutoff = _slot_batch_last_sequence(world, event)
    # A silence timer is never delivered, so its window is the day's report turn: it opens
    # where that turn opens.  Using the timer's own sequence would key the window on an
    # opaque digest, which no visible-only replay can reconstruct.
    opened = cutoff if event.event_class is EventClass.FOLLOW_UP else event.sequence_no
    cohort = (
        "follow_up"
        if event.event_class is EventClass.FOLLOW_UP
        else "user"
        if event.event_class is EventClass.USER
        else "birth"
        if outcome.rule.from_situation is None
        else "continuation"
    )
    candidate = outcome.candidate_action
    return DecisionTruth(
        event.event_id,
        event.event_id,
        obligation.obligation_id,
        event.day,
        opened,
        cutoff,
        None,
        candidate,
        candidate,
        SuppressionReason.NONE,
        cohort,
    )


def decision_truths_for_day(world: World, day: int) -> tuple[DecisionTruth, ...]:
    cache: dict[int, tuple[DecisionTruth, ...]] = getattr(
        world, "_decision_truths_by_day", {}
    )
    if day in cache:
        return cache[day]
    windows = tuple(
        truth
        for event in world.scheduled_events_by_day.get(day, ())
        if (truth := decision_truth_for_event(world, event)) is not None
    )
    cache[day] = windows
    object.__setattr__(world, "_decision_truths_by_day", cache)
    return windows
