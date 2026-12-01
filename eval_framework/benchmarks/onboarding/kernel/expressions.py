"""Closed declarative guard and register-update vocabulary for family EFSMs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, TypeAlias


class EventView(Protocol):
    subject: object | None
    revision: int | None
    epoch: int | None


class Guard(Protocol):
    def evaluate(self, registers: object, event: EventView) -> bool: ...

    def register_reads(self) -> frozenset[str]: ...


@dataclass(frozen=True)
class Always:
    def evaluate(self, registers: object, event: EventView) -> bool:
        return True

    def register_reads(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class RegisterEquals:
    name: str
    value: object

    def evaluate(self, registers: object, event: EventView) -> bool:
        return getattr(registers, self.name) == self.value

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.name})


@dataclass(frozen=True)
class RegisterContains:
    name: str
    value: object

    def evaluate(self, registers: object, event: EventView) -> bool:
        return self.value in getattr(registers, self.name)

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.name})


def _read_path(registers: object, path: str) -> object:
    value = registers
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _replace_path(registers: object, path: str, value: object) -> object:
    head, separator, tail = path.partition(".")
    if not separator:
        return replace(registers, **{head: value})
    return replace(
        registers,
        **{head: _replace_path(getattr(registers, head), tail, value)},
    )


@dataclass(frozen=True)
class VersionIsCurrent:
    path: str
    approved: bool = False

    def evaluate(self, registers: object, event: EventView) -> bool:
        del event
        state = _read_path(registers, self.path)
        field = "current_approved" if self.approved else "current_received"
        return bool(getattr(state, field))

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.path})


@dataclass(frozen=True)
class EventRevisionMeetsRequired:
    path: str

    def evaluate(self, registers: object, event: EventView) -> bool:
        state = _read_path(registers, self.path)
        return event.revision is not None and event.revision >= state.required

    def register_reads(self) -> frozenset[str]:
        return frozenset({f"{self.path}.required"})


@dataclass(frozen=True)
class EventSubjectEquals:
    value: object

    def evaluate(self, registers: object, event: EventView) -> bool:
        return event.subject == self.value

    def register_reads(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class ClosureReady:
    closure: object

    def evaluate(self, registers: object, event: EventView) -> bool:
        del event
        return bool(self.closure.ready(registers))

    def register_reads(self) -> frozenset[str]:
        return self.closure.register_reads()


@dataclass(frozen=True)
class AfterAddContainsAll:
    """Whether adding the current event subject completes a finite register set."""

    name: str
    required: frozenset[object]

    def evaluate(self, registers: object, event: EventView) -> bool:
        if event.subject is None:
            return False
        values = frozenset(getattr(registers, self.name)) | {event.subject}
        return self.required <= values

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.name})


@dataclass(frozen=True)
class AllOf:
    terms: tuple[GuardExpr, ...]

    def evaluate(self, registers: object, event: EventView) -> bool:
        return all(term.evaluate(registers, event) for term in self.terms)

    def register_reads(self) -> frozenset[str]:
        return frozenset().union(*(term.register_reads() for term in self.terms))


@dataclass(frozen=True)
class AnyOf:
    terms: tuple[GuardExpr, ...]

    def evaluate(self, registers: object, event: EventView) -> bool:
        return any(term.evaluate(registers, event) for term in self.terms)

    def register_reads(self) -> frozenset[str]:
        return frozenset().union(*(term.register_reads() for term in self.terms))


@dataclass(frozen=True)
class Not:
    term: GuardExpr

    def evaluate(self, registers: object, event: EventView) -> bool:
        return not self.term.evaluate(registers, event)

    def register_reads(self) -> frozenset[str]:
        return self.term.register_reads()


GuardExpr: TypeAlias = (
    Always
    | RegisterEquals
    | RegisterContains
    | VersionIsCurrent
    | EventRevisionMeetsRequired
    | EventSubjectEquals
    | ClosureReady
    | AfterAddContainsAll
    | AllOf
    | AnyOf
    | Not
)


class Update(Protocol):
    def apply(self, registers: object, event: EventView) -> object: ...

    def register_writes(self) -> frozenset[str]: ...

    def register_reads(self) -> frozenset[str]: ...


@dataclass(frozen=True)
class SetValue:
    name: str
    value: object

    def apply(self, registers: object, event: EventView) -> object:
        return replace(registers, **{self.name: self.value})

    def register_writes(self) -> frozenset[str]:
        return frozenset({self.name})

    def register_reads(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class AddEventSubject:
    name: str

    def apply(self, registers: object, event: EventView) -> object:
        if event.subject is None:
            return registers
        values = frozenset(getattr(registers, self.name)) | {event.subject}
        return replace(registers, **{self.name: values})

    def register_writes(self) -> frozenset[str]:
        return frozenset({self.name})

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.name})


@dataclass(frozen=True)
class RemoveEventSubject:
    name: str

    def apply(self, registers: object, event: EventView) -> object:
        if event.subject is None:
            return registers
        values = frozenset(getattr(registers, self.name)) - {event.subject}
        return replace(registers, **{self.name: values})

    def register_writes(self) -> frozenset[str]:
        return frozenset({self.name})

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.name})


@dataclass(frozen=True)
class SaturatingIncrement:
    name: str
    maximum: int

    def apply(self, registers: object, event: EventView) -> object:
        value = min(int(getattr(registers, self.name)) + 1, self.maximum)
        return replace(registers, **{self.name: value})

    def register_writes(self) -> frozenset[str]:
        return frozenset({self.name})

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.name})


@dataclass(frozen=True)
class SetVersionFromEvent:
    path: str
    field: str
    maximum: bool = True

    def apply(self, registers: object, event: EventView) -> object:
        if event.revision is None:
            raise ValueError(f"{self.path}.{self.field}: event has no revision")
        state = _read_path(registers, self.path)
        value = (
            max(int(getattr(state, self.field)), event.revision)
            if self.maximum
            else event.revision
        )
        return _replace_path(
            registers,
            self.path,
            replace(state, **{self.field: value}),
        )

    def register_writes(self) -> frozenset[str]:
        return frozenset({f"{self.path}.{self.field}"})

    def register_reads(self) -> frozenset[str]:
        return (
            frozenset({f"{self.path}.{self.field}"})
            if self.maximum
            else frozenset()
        )


@dataclass(frozen=True)
class SetEpochFromEvent:
    name: str
    maximum: bool = True

    def apply(self, registers: object, event: EventView) -> object:
        if event.epoch is None:
            raise ValueError(f"{self.name}: event has no epoch")
        value = (
            max(int(getattr(registers, self.name)), event.epoch)
            if self.maximum
            else event.epoch
        )
        return replace(registers, **{self.name: value})

    def register_writes(self) -> frozenset[str]:
        return frozenset({self.name})

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.name}) if self.maximum else frozenset()


@dataclass(frozen=True)
class SetScalarFromVersion:
    name: str
    path: str
    field: str = "required"

    def apply(self, registers: object, event: EventView) -> object:
        del event
        state = _read_path(registers, self.path)
        return replace(registers, **{self.name: int(getattr(state, self.field))})

    def register_writes(self) -> frozenset[str]:
        return frozenset({self.name})

    def register_reads(self) -> frozenset[str]:
        return frozenset({f"{self.path}.{self.field}"})


@dataclass(frozen=True)
class InvalidateEventRevision:
    path: str

    def apply(self, registers: object, event: EventView) -> object:
        if event.revision is None:
            raise ValueError(f"{self.path}: event has no revision")
        state = _read_path(registers, self.path)
        updated = replace(
            state,
            invalidated=state.invalidated | frozenset({event.revision}),
        )
        return _replace_path(registers, self.path, updated)

    def register_writes(self) -> frozenset[str]:
        return frozenset({f"{self.path}.invalidated"})

    def register_reads(self) -> frozenset[str]:
        return frozenset({f"{self.path}.invalidated"})


UpdateSpec: TypeAlias = (
    SetValue
    | AddEventSubject
    | RemoveEventSubject
    | SaturatingIncrement
    | SetVersionFromEvent
    | SetEpochFromEvent
    | SetScalarFromVersion
    | InvalidateEventRevision
)


def apply_updates(
    registers: object,
    event: EventView,
    updates: tuple[UpdateSpec, ...],
) -> object:
    current = registers
    for update in updates:
        current = update.apply(current, event)
    return current


def render_guard(guard: GuardExpr) -> str:
    if isinstance(guard, Always):
        return "always"
    if isinstance(guard, RegisterEquals):
        return f"{guard.name} == {guard.value}"
    if isinstance(guard, RegisterContains):
        return f"{guard.name} contains {guard.value}"
    if isinstance(guard, VersionIsCurrent):
        suffix = "approved_current" if guard.approved else "received_current"
        return f"{guard.path}.{suffix}"
    if isinstance(guard, EventRevisionMeetsRequired):
        return f"event.revision >= {guard.path}.required"
    if isinstance(guard, EventSubjectEquals):
        return f"event.subject == {guard.value}"
    if isinstance(guard, ClosureReady):
        reads = ",".join(sorted(guard.register_reads()))
        return f"closure_ready({reads})"
    if isinstance(guard, AfterAddContainsAll):
        values = ",".join(sorted(str(item) for item in guard.required))
        return f"after_add(event.subject), {guard.name} contains_all {{{values}}}"
    if isinstance(guard, AllOf):
        return "all(" + "; ".join(render_guard(term) for term in guard.terms) + ")"
    if isinstance(guard, AnyOf):
        return "any(" + "; ".join(render_guard(term) for term in guard.terms) + ")"
    return f"not({render_guard(guard.term)})"


def render_update(update: UpdateSpec) -> str:
    if isinstance(update, SetValue):
        return f"set {update.name}={update.value}"
    if isinstance(update, AddEventSubject):
        return f"add event.subject to {update.name}"
    if isinstance(update, RemoveEventSubject):
        return f"remove event.subject from {update.name}"
    if isinstance(update, SetVersionFromEvent):
        return f"set {update.path}.{update.field}=event.revision"
    if isinstance(update, SetEpochFromEvent):
        return f"set {update.name}=event.epoch"
    if isinstance(update, SetScalarFromVersion):
        return f"set {update.name}={update.path}.{update.field}"
    if isinstance(update, InvalidateEventRevision):
        return f"invalidate event.revision in {update.path}"
    return f"increment {update.name} capped at {update.maximum}"
