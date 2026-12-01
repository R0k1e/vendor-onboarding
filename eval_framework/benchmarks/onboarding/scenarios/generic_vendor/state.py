"""Generic typed-EFSM replay and report projection.

The module contains no family graph and no dated waypoint representation.  It interprets rule ids
owned by ``machines.registry`` and projects report truth from a base state plus overlays.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionRequirement,
    Lane,
    Situation,
    MachineConfiguration,
    MachineEvent,
    ReportView,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    machine_for,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    StepResult,
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    is_overdue,
    project_report_view,
)

if TYPE_CHECKING:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
        ScheduledEvent,
    )
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
        World,
    )


@dataclass(frozen=True)
class Obligation:
    obligation_id: str
    family_id: str
    vendor_id: str
    lane: Lane
    birth_day: int
    w: int
    terminal_day: int

    @property
    def normal_budget_end(self) -> int:
        return self.birth_day + self.w - 1


def replay_base_state(
    family_id: str,
    events: tuple[MachineEvent, ...],
) -> Situation | None:
    return replay_configuration(family_id, events).location


def replay_configuration(
    family_id: str,
    events: tuple[MachineEvent, ...],
) -> MachineConfiguration:
    machine = machine_for(family_id)
    configuration = initial_configuration(machine)
    for event in events:
        configuration = step(machine, configuration, event).configuration
    return configuration


def configuration_on_day(
    world: World,
    obligation: Obligation,
    day: int,
) -> MachineConfiguration:
    events = tuple(
        event.machine_event
        for event in world.events_for_obligation(obligation.obligation_id)
        if event.day <= day
    )
    return replay_configuration(obligation.family_id, events)


def report_view_on_day(
    world: World,
    obligation: Obligation,
    day: int,
) -> ReportView:
    """Project the business report view from the exact typed configuration."""
    configuration = configuration_on_day(world, obligation, day)
    view = project_report_view(obligation.family_id, configuration)
    return replace(view, overdue=is_overdue(view, obligation.birth_day, day))


def configuration_before_event(
    world: World,
    event: ScheduledEvent,
) -> MachineConfiguration:
    if event.obligation_id is None:
        raise ValueError(f"{event.event_id}: event has no obligation")
    obligation = world.obligation(event.obligation_id)
    prior_items = []
    for item in world.events_for_obligation(event.obligation_id):
        if item.event_id == event.event_id:
            break
        prior_items.append(item.machine_event)
    prior = tuple(prior_items)
    return replay_configuration(obligation.family_id, prior)


def step_for_event(world: World, event: ScheduledEvent) -> StepResult:
    if event.obligation_id is None:
        raise ValueError(f"{event.event_id}: event has no obligation")
    obligation = world.obligation(event.obligation_id)
    return step(
        machine_for(obligation.family_id),
        configuration_before_event(world, event),
        event.machine_event,
    )


def _deletion_counterfactuals(
    world: World,
    event: ScheduledEvent,
) -> tuple[
    StepResult,
    tuple[tuple[ScheduledEvent, StepResult | None], ...],
]:
    """Replay every single-prior-event deletion for one visible event.

    ``None`` means that deleting the prior event makes the remaining visible prefix or the
    current event illegal.  Keeping this authority in one helper prevents the state and Action
    certificates from silently using different replay semantics.
    """
    cache: dict[
        str,
        tuple[StepResult, tuple[tuple[ScheduledEvent, StepResult | None], ...]],
    ] = getattr(world, "_deletion_counterfactual_cache", {})
    if event.event_id in cache:
        return cache[event.event_id]
    if event.obligation_id is None:
        raise ValueError(f"{event.event_id}: event has no obligation")
    obligation = world.obligation(event.obligation_id)
    machine = machine_for(obligation.family_id)
    events = world.events_for_obligation(event.obligation_id)
    index = next(i for i, item in enumerate(events) if item.event_id == event.event_id)
    expected = step_for_event(world, event)
    counterfactuals: list[tuple[ScheduledEvent, StepResult | None]] = []
    for removed in range(index):
        configuration = initial_configuration(machine)
        try:
            for prior_index, prior_event in enumerate(events[:index]):
                if prior_index != removed:
                    configuration = step(
                        machine, configuration, prior_event.machine_event
                    ).configuration
            alternative = step(machine, configuration, event.machine_event)
        except ValueError:
            counterfactuals.append((events[removed], None))
            continue
        counterfactuals.append((events[removed], alternative))
    result = expected, tuple(counterfactuals)
    cache[event.event_id] = result
    object.__setattr__(world, "_deletion_counterfactual_cache", cache)
    return result


def state_causal_certificate_for_event(
    world: World, event: ScheduledEvent
) -> tuple[str, ...]:
    """Return prior events essential to the exact next EFSM configuration or Action.

    This is a state-transition diagnostic.  It must not be used as the Action difficulty axis:
    a prior event can change hidden configuration while leaving the six-field Action unchanged.
    """
    cache: dict[str, tuple[str, ...]] = getattr(
        world, "_state_causal_certificate_cache", {}
    )
    if event.event_id in cache:
        return cache[event.event_id]
    expected, counterfactuals = _deletion_counterfactuals(world, event)
    essential = [
        prior.event_id
        for prior, alternative in counterfactuals
        if alternative is None
        or alternative.configuration != expected.configuration
        or alternative.candidate_action != expected.candidate_action
    ]
    certificate = tuple((*essential, event.event_id))
    cache[event.event_id] = certificate
    object.__setattr__(world, "_state_causal_certificate_cache", cache)
    return certificate


def action_dependency_certificate_for_event(
    world: World, event: ScheduledEvent
) -> tuple[str, ...]:
    """Return prior events essential to deriving the exact six-field Action.

    A prior event is Action-essential iff deleting it makes replay illegal or changes the
    candidate Action.  Configuration-only differences are deliberately excluded so this depth
    cannot be inflated by inert provenance that the Action projection never reads.
    """
    cache: dict[str, tuple[str, ...]] = getattr(
        world, "_action_dependency_certificate_cache", {}
    )
    if event.event_id in cache:
        return cache[event.event_id]
    expected = step_for_event(world, event)
    if expected.candidate_action is not None:
        case_epoch = int(getattr(expected.configuration.registers, "case_epoch"))
        if expected.candidate_action.epoch == case_epoch:
            events = world.events_for_obligation(event.obligation_id or "")
            index = next(
                i for i, item in enumerate(events) if item.event_id == event.event_id
            )
            certificate = tuple(item.event_id for item in events[: index + 1])
            cache[event.event_id] = certificate
            object.__setattr__(world, "_action_dependency_certificate_cache", cache)
            return certificate
    expected, counterfactuals = _deletion_counterfactuals(world, event)
    essential = [
        prior.event_id
        for prior, alternative in counterfactuals
        if alternative is None
        or alternative.candidate_action != expected.candidate_action
    ]
    certificate = tuple((*essential, event.event_id))
    cache[event.event_id] = certificate
    object.__setattr__(world, "_action_dependency_certificate_cache", cache)
    return certificate


def counterfactual_action_dependency_certificate_for_event(
    world: World, event: ScheduledEvent
) -> tuple[str, ...]:
    """Compute the Action certificate only by replaying every deletion.

    Production serialization may use the proved ``case_epoch`` fast path above.  Formal gates
    call this independent implementation and require both certificates to be identical.
    """
    expected, counterfactuals = _deletion_counterfactuals(world, event)
    essential = [
        prior.event_id
        for prior, alternative in counterfactuals
        if alternative is None
        or alternative.candidate_action != expected.candidate_action
    ]
    return tuple((*essential, event.event_id))


def _semantic_action(action: ActionRequirement | None) -> ActionRequirement | None:
    """Drop only the case-epoch binding while preserving the business Action fields."""
    return replace(action, epoch=None) if action is not None else None


def semantic_action_dependency_certificate_for_event(
    world: World, event: ScheduledEvent
) -> tuple[str, ...]:
    """Return the visible history essential to the business Action, excluding case epoch.

    ``action_dependency_certificate_for_event`` is intentionally exact and therefore includes
    the monotonically bound case epoch.  This parallel certificate measures semantic memory:
    deleting a prior event matters only when the channel, recipient, subject, operation, or
    revision changes (or replay becomes illegal).  It is an analysis axis, never a scorer input.
    """
    expected, counterfactuals = _deletion_counterfactuals(world, event)
    expected_action = _semantic_action(expected.candidate_action)
    essential = [
        prior.event_id
        for prior, alternative in counterfactuals
        if alternative is None
        or _semantic_action(alternative.candidate_action) != expected_action
    ]
    return tuple((*essential, event.event_id))


def is_open(obligation: Obligation, day: int) -> bool:
    """An obligation is open at end of day iff born and not yet terminal."""
    return obligation.birth_day <= day < obligation.terminal_day
