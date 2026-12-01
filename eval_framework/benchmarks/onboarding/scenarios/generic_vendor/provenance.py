"""Action-expression register-read provenance for semantic pressure metrics."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, TYPE_CHECKING

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    MachineConfiguration,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    machine_for,
)

if TYPE_CHECKING:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
        ScheduledEvent,
    )
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
        World,
    )


@dataclass
class _ReadTrace:
    paths: set[str]

    def record(self, path: str) -> None:
        self.paths.add(path)


class _TracingValue:
    """A transparent value proxy that records leaf register accesses."""

    __slots__ = ("_value", "_path", "_trace")

    def __init__(self, value: object, path: str, trace: _ReadTrace) -> None:
        self._value = value
        self._path = path
        self._trace = trace

    @staticmethod
    def unwrap(value: object) -> object:
        return value._value if isinstance(value, _TracingValue) else value

    def __getattr__(self, name: str) -> object:
        value = self._value
        if name == "current_received" and hasattr(value, "required"):
            received = getattr(self, "received")
            required = getattr(self, "required")
            invalidated = getattr(self, "invalidated")
            return received >= required and received not in invalidated
        if name == "current_approved" and hasattr(value, "approved"):
            approved = getattr(self, "approved")
            required = getattr(self, "required")
            invalidated = getattr(self, "invalidated")
            return approved >= required and approved not in invalidated
        child = getattr(value, name)
        if not is_dataclass(child):
            self._trace.record(f"{self._path}.{name}")
        return _TracingValue(child, f"{self._path}.{name}", self._trace)

    def __int__(self) -> int:
        return int(self._value)

    def __index__(self) -> int:
        return int(self._value)

    def __bool__(self) -> bool:
        return bool(self._value)

    def __hash__(self) -> int:
        return hash(self._value)

    def __str__(self) -> str:
        return str(self._value)

    def __repr__(self) -> str:
        return repr(self._value)

    def __contains__(self, item: object) -> bool:
        return self.unwrap(item) in self._value  # type: ignore[operator]

    def __iter__(self):
        return iter(self._value)  # type: ignore[union-attr]

    def _compare(self, other: object, operation) -> bool:
        return operation(self._value, self.unwrap(other))

    def __eq__(self, other: object) -> bool:
        return self._value == self.unwrap(other)

    def __lt__(self, other: object) -> bool:
        return self._compare(other, lambda left, right: left < right)

    def __le__(self, other: object) -> bool:
        return self._compare(other, lambda left, right: left <= right)

    def __gt__(self, other: object) -> bool:
        return self._compare(other, lambda left, right: left > right)

    def __ge__(self, other: object) -> bool:
        return self._compare(other, lambda left, right: left >= right)


def action_register_read_paths(
    prior: MachineConfiguration,
    event: object,
    next_configuration: MachineConfiguration,
    action_expression: object | None,
) -> tuple[str, ...]:
    """Trace the concrete Action expression branch, not its static dependency declaration."""
    if action_expression is None:
        return ()
    trace = _ReadTrace(set())
    traced_prior = MachineConfiguration(
        prior.location,
        _TracingValue(prior.registers, "registers", trace),
    )
    traced_next = MachineConfiguration(
        next_configuration.location,
        _TracingValue(next_configuration.registers, "registers", trace),
    )
    action_expression.evaluate(traced_prior, event, traced_next)
    prefix = "registers."
    return tuple(
        sorted(path[len(prefix) :] for path in trace.paths if path.startswith(prefix))
    )


def _leaf_paths(value: object, prefix: str = "") -> tuple[str, ...]:
    if not is_dataclass(value):
        return (prefix,)
    paths: list[str] = []
    for field in fields(value):
        path = f"{prefix}.{field.name}" if prefix else field.name
        paths.extend(_leaf_paths(getattr(value, field.name), path))
    return tuple(paths)


def _writer_for(read_path: str, writers: dict[str, str], birth_event_id: str) -> str:
    candidates = [
        (path, event_id)
        for path, event_id in writers.items()
        if read_path == path
        or read_path.startswith(f"{path}.")
        or path.startswith(f"{read_path}.")
    ]
    if not candidates:
        return birth_event_id
    return max(candidates, key=lambda row: len(row[0]))[1]


def action_read_provenance(world: World, event: ScheduledEvent) -> dict[str, Any]:
    """Return business-register provenance for the Action at ``event``.

    ``case_epoch`` is intentionally excluded.  The event tape and EFSM replay remain the only
    truth source; this function only observes the already-declared Action expression branch.
    """
    if event.obligation_id is None:
        raise ValueError(f"{event.event_id}: event has no obligation")
    obligation = world.obligation(event.obligation_id)
    items = world.events_for_obligation(event.obligation_id)
    index = next(i for i, item in enumerate(items) if item.event_id == event.event_id)
    machine = machine_for(obligation.family_id)
    configuration = initial_configuration(machine)
    birth_event_id = items[0].event_id
    writers = {
        path: birth_event_id
        for path in _leaf_paths(configuration.registers)
        if not path.startswith("case_epoch")
    }
    reads: tuple[str, ...] = ()
    for item_index, item in enumerate(items[: index + 1]):
        prior = configuration
        outcome = step(machine, configuration, item.machine_event)
        for write in outcome.register_writes:
            if not write.startswith("case_epoch"):
                writers[write] = item.event_id
        if item_index == index:
            reads = action_register_read_paths(
                prior,
                item.machine_event,
                outcome.configuration,
                outcome.rule.action,
            )
        configuration = outcome.configuration

    business_reads = tuple(path for path in reads if not path.startswith("case_epoch"))
    source_ids = tuple(
        dict.fromkeys(
            _writer_for(path, writers, birth_event_id) for path in business_reads
        )
    )
    sequence_by_id = {item.event_id: item.sequence_no for item in items}
    day_by_id = {item.event_id: item.day for item in items}
    source_ids = tuple(
        sorted(source_ids, key=lambda event_id: sequence_by_id.get(event_id, -1))
    )
    earliest_sequence = min(
        (sequence_by_id[event_id] for event_id in source_ids),
        default=event.sequence_no,
    )
    earliest_day = min(
        (day_by_id[event_id] for event_id in source_ids),
        default=event.day,
    )
    return {
        "register_read_paths": list(business_reads),
        "semantic_source_event_ids": list(source_ids),
        "semantic_history_span_events": event.sequence_no - earliest_sequence,
        "semantic_history_span_days": event.day - earliest_day,
        "semantic_join_width": len(source_ids),
    }
