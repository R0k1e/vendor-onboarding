"""The sole transition, register-update, and candidate-action execution engine."""

from __future__ import annotations

from dataclasses import dataclass

from eval_framework.benchmarks.onboarding.kernel.expressions import (
    apply_updates,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    validate_event_transition,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionRequirement,
    AtomicEdge,
    EventKind,
    FamilyMachineSpec,
    MachineConfiguration,
    MachineEvent,
)


@dataclass(frozen=True)
class StepResult:
    configuration: MachineConfiguration
    rule: AtomicEdge
    candidate_action: ActionRequirement | None
    register_reads: frozenset[str]
    register_writes: frozenset[str]


def step(
    machine: FamilyMachineSpec,
    configuration: MachineConfiguration,
    event: MachineEvent,
) -> StepResult:
    if not isinstance(configuration.registers, machine.register_type):
        raise TypeError(
            f"{machine.family.family_id}: expected {machine.register_type.__name__}, "
            f"got {type(configuration.registers).__name__}"
        )
    enabled = tuple(
        rule
        for rule in machine.transitions
        if rule.from_situation is configuration.location
        and rule.event_kind is event.kind
        and rule.guard.evaluate(configuration.registers, event)
    )
    if len(enabled) != 1:
        current = configuration.location.value if configuration.location else "none"
        raise ValueError(
            f"{machine.family.family_id}/{current}+{event.kind.value}: "
            f"expected one enabled rule, found {len(enabled)}"
        )
    rule = enabled[0]
    registers = apply_updates(configuration.registers, event, rule.updates)
    writes = frozenset().union(*(update.register_writes() for update in rule.updates))
    update_reads = frozenset().union(
        *(update.register_reads() for update in rule.updates)
    )
    next_configuration = MachineConfiguration(
        rule.to_situation.evaluate(registers), registers
    )
    validate_event_transition(
        machine.family.family_id,
        configuration,
        event,
        next_configuration,
    )
    candidate_action = (
        rule.action.evaluate(configuration, event, next_configuration)
        if rule.action is not None
        else None
    )
    return StepResult(
        next_configuration,
        rule,
        candidate_action,
        rule.guard.register_reads()
        | (rule.action.register_reads() if rule.action is not None else frozenset())
        | update_reads
        | rule.to_situation.register_reads(),
        writes,
    )


def initial_configuration(machine: FamilyMachineSpec) -> MachineConfiguration:
    return MachineConfiguration(None, machine.initial_registers)


def configuration_fingerprint(
    configuration: MachineConfiguration,
) -> tuple[object, object]:
    """Lossless material fingerprint: location plus the closed typed register value."""
    return configuration.location, configuration.registers


def closure_plan(
    machine: FamilyMachineSpec,
    configuration: MachineConfiguration,
) -> tuple[MachineEvent, ...]:
    """Build one canonical finite repair path through the same EFSM executor."""
    plan: list[MachineEvent] = []
    current = configuration
    for _ in range(256):
        if any(
            state.situation is current.location and state.terminal
            for state in machine.states
        ):
            return tuple(plan)
        if machine.closure.ready(current.registers):
            closing = MachineEvent(EventKind.CLOSURE_CONFIRMED)
            step(machine, current, closing)
            return tuple((*plan, closing))
        prior_rank = machine.closure.rank(current.registers)
        improving = []
        for event in machine.closure.repair_candidates(current.registers):
            try:
                outcome = step(machine, current, event)
            except ValueError:
                # Not enabled, or a no-op, from this configuration: a case that
                # left the ordinary course can make a listed repair moot.
                continue
            rank = machine.closure.rank(outcome.configuration.registers)
            if rank < prior_rank:
                improving.append((event_key(event), event, outcome.configuration))
        if not improving:
            raise ValueError(
                f"{machine.family.family_id}: no rank-decreasing closure repair "
                f"from rank={prior_rank}"
            )
        _key, event, current = min(improving, key=lambda row: row[0])
        plan.append(event)
    raise ValueError(f"{machine.family.family_id}: closure plan exceeded 256 steps")


def event_key(event: MachineEvent) -> tuple[str, str, int, int, str]:
    return (
        event.kind.value,
        event.subject.value if event.subject is not None else "",
        event.revision if event.revision is not None else -1,
        event.epoch if event.epoch is not None else -1,
        event.source.value,
    )
