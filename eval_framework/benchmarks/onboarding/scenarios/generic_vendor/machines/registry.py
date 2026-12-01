"""Single registry and validation authority for all family machines."""

from __future__ import annotations

from collections import defaultdict, deque
from random import Random

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.action_expressions import (
    StaticAction,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.closure_expressions import (
    VersionedClosure,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    AtomicEdge,
    Channel,
    FamilyMachineSpec,
    MachineEvent,
    FamilySpec,
    RecipientClass,
    Situation,
    StateSpec,
    TransitionRole,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.payment import (
    MACHINE as PAYMENT_MACHINE,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.risk import (
    MACHINE as RISK_MACHINE,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.supplier import (
    MACHINE as SUPPLIER_MACHINE,
    next_normal_event as supplier_next_normal_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.payment import (
    next_normal_event as payment_next_normal_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.risk import (
    next_normal_event as risk_next_normal_event,
)

CONTRACT_VERSION = "vendor_onboarding_mail_action_contract"

_MACHINES: tuple[FamilyMachineSpec, ...] = (
    SUPPLIER_MACHINE,
    PAYMENT_MACHINE,
    RISK_MACHINE,
)
_MACHINES_BY_FAMILY = {machine.family.family_id: machine for machine in _MACHINES}
_NORMAL_EVENT_PLANNERS = {
    "supplier_onboarding": supplier_next_normal_event,
    "payment_cleanup": payment_next_normal_event,
    "risk_audit": risk_next_normal_event,
}
_FAMILY_SPECS = tuple(machine.family for machine in _MACHINES)
_TRANSITION_RULES = tuple(rule for machine in _MACHINES for rule in machine.transitions)
_STATE_BY_SITUATION = {
    state.situation: state for machine in _MACHINES for state in machine.states
}
_STATE_SPECS = tuple(_STATE_BY_SITUATION.values())
_STATES = {state.situation: state for state in _STATE_SPECS}


def machine_for(family_id: str) -> FamilyMachineSpec:
    return _MACHINES_BY_FAMILY[family_id]


def all_states() -> tuple[StateSpec, ...]:
    return _STATE_SPECS


def state_spec(situation: Situation) -> StateSpec:
    return _STATES[situation]


def all_families() -> tuple[FamilySpec, ...]:
    return _FAMILY_SPECS


def family_spec(family_id: str) -> FamilySpec:
    return machine_for(family_id).family


def next_normal_event(
    family_id: str, registers: object, cursor: int, rng: Random
) -> MachineEvent:
    """Dispatch continuation planning to the owning family module."""
    try:
        planner = _NORMAL_EVENT_PLANNERS[family_id]
    except KeyError as exc:
        raise KeyError(f"unknown family planner {family_id!r}") from exc
    return planner(registers, cursor, rng)


def all_transition_rules() -> tuple[AtomicEdge, ...]:
    return _TRANSITION_RULES


def rules_for_family(family_id: str) -> tuple[AtomicEdge, ...]:
    return machine_for(family_id).transitions


def birth_rule(family_id: str) -> AtomicEdge:
    matches = tuple(
        rule
        for rule in rules_for_family(family_id)
        if rule.role is TransitionRole.BIRTH
    )
    if len(matches) != 1:
        raise ValueError(f"{family_id}: expected one birth rule, found {len(matches)}")
    return matches[0]


def continuation_rules(
    family_id: str,
    from_situation: Situation,
) -> tuple[AtomicEdge, ...]:
    return tuple(
        rule
        for rule in rules_for_family(family_id)
        if rule.from_situation is from_situation
        and rule.role is TransitionRole.CONTINUATION
    )


def reachable_states(family_id: str) -> frozenset[Situation]:
    starts = birth_rule(family_id).to_situation.possible_locations()
    reached: set[Situation] = set(starts)
    queue: deque[Situation] = deque(starts)
    while queue:
        current = queue.popleft()
        for rule in rules_for_family(family_id):
            for target in rule.to_situation.possible_locations():
                if rule.from_situation is current and target not in reached:
                    reached.add(target)
                    queue.append(target)
    return frozenset(reached)


_INTERNAL_RECIPIENTS = frozenset(
    {
        RecipientClass.PROCUREMENT_INTERNAL,
        RecipientClass.AP_INTERNAL,
        RecipientClass.RISK_INTERNAL,
        RecipientClass.LEGAL_INTERNAL,
    }
)


def _validate_registry() -> None:
    if len(_MACHINES_BY_FAMILY) != len(_MACHINES):
        raise ValueError("duplicate family machine id")
    if len({rule.rule_id for rule in _TRANSITION_RULES}) != len(_TRANSITION_RULES):
        raise ValueError("duplicate transition rule id")
    report_truth_by_situation: dict[Situation, set[StateSpec]] = defaultdict(set)
    for machine in _MACHINES:
        for state in machine.states:
            report_truth_by_situation[state.situation].add(state)
    inconsistent = {
        situation: specs
        for situation, specs in report_truth_by_situation.items()
        if len(specs) > 1
    }
    if inconsistent:
        raise ValueError(f"inconsistent shared state report truth: {inconsistent}")

    for machine in _MACHINES:
        if not isinstance(machine.closure, VersionedClosure):
            raise ValueError(
                f"{machine.family.family_id}: closure must use the closed AST"
            )
        if not isinstance(machine.initial_registers, machine.register_type):
            raise ValueError(
                f"{machine.family.family_id}: initial register type mismatch"
            )
        if not machine.registers:
            raise ValueError(
                f"{machine.family.family_id}: requires typed registers"
            )
        if tuple(machine.context_fields) != tuple(vars(machine.initial_registers)):
            raise ValueError(
                f"{machine.family.family_id}: report context must cover every register once"
            )
        if not machine.closure.register_reads():
            raise ValueError(
                f"{machine.family.family_id}: closure must read typed registers"
            )
        local_states = {state.situation: state for state in machine.states}
        if len(local_states) != len(machine.states):
            raise ValueError(f"{machine.family.family_id}: duplicate state")
        births = [
            rule for rule in machine.transitions if rule.role is TransitionRole.BIRTH
        ]
        if len(births) != 1:
            raise ValueError(
                f"{machine.family.family_id}: expected one birth, found {len(births)}"
            )
        reachable = reachable_states(machine.family.family_id)
        if Situation.RESOLVED not in reachable:
            raise ValueError(f"{machine.family.family_id}: terminal is unreachable")
        closes = [
            rule for rule in machine.transitions if rule.role is TransitionRole.CLOSE
        ]
        if len(closes) != 1:
            raise ValueError(
                f"{machine.family.family_id}: expected one reachable close edge"
            )
        for situation in reachable:
            spec = local_states[situation]
            outgoing = [
                rule for rule in machine.transitions if rule.from_situation is situation
            ]
            if spec.terminal:
                if outgoing:
                    raise ValueError(
                        f"{machine.family.family_id}/{situation}: terminal has outgoing rules"
                    )
                continue
        for rule in machine.transitions:
            if not rule.to_situation.possible_locations() <= local_states.keys():
                raise ValueError(f"{rule.rule_id}: target state not owned by family")
            if (
                rule.from_situation is not None
                and rule.from_situation not in local_states
            ):
                raise ValueError(f"{rule.rule_id}: source state not owned by family")
            if rule.action is None:
                continue
            if not isinstance(rule.action, StaticAction):
                continue
            requirement = rule.action.requirement
            if requirement.channel is Channel.EXTERNAL_EMAIL:
                if requirement.recipient is not RecipientClass.SUPPLIER_EXTERNAL:
                    raise ValueError(
                        f"{rule.rule_id}: external action recipient mismatch"
                    )
            elif requirement.recipient not in _INTERNAL_RECIPIENTS:
                raise ValueError(f"{rule.rule_id}: internal action recipient mismatch")

        continuations = tuple(
            rule
            for rule in machine.transitions
            if rule.role is TransitionRole.CONTINUATION and rule.action is not None
        )
        if not continuations:
            continue
        if not any(
            rule.guard.register_reads() | rule.action.register_reads()
            for rule in continuations
            if rule.action is not None
        ):
            raise ValueError(
                f"{machine.family.family_id}: continuation actions do not read registers"
            )
        writes = frozenset().union(
            *(
                update.register_writes()
                for rule in machine.transitions
                for update in rule.updates
            )
        )
        reads = frozenset().union(
            *(
                rule.guard.register_reads()
                | rule.to_situation.register_reads()
                | (
                    rule.action.register_reads()
                    if rule.action is not None
                    else frozenset()
                )
                for rule in continuations
            )
        )
        overlaps = any(
            read == write
            or read.startswith(write + ".")
            or write.startswith(read + ".")
            for read in reads
            for write in writes
        )
        if not writes or not overlaps:
            raise ValueError(
                f"{machine.family.family_id}: guarded actions lack prior-event register writes"
            )


_validate_registry()
