"""Typed, totally ordered event stream for Vendor Onboarding."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TypeAlias

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    MachineEvent,
)


class EventClass(StrEnum):
    DAY_OPEN = "day_open"
    EMAIL = "email"
    USER = "user"
    REPORT_CUTOFF = "report_cutoff"
    FOLLOW_UP = "follow_up"


REPORT_CUTOFF_SLOT = 100
"""Last slot of a business day.

The chase timer shares it with the report cutoff so a chase is always the day's final
slot: the agent has seen everything the day held before it has to decide.
"""

SILENT_DAYS_BEFORE_FOLLOW_UP = 3
"""Business days an obligation may sit silent before the supplier is chased.

The chase is a timer, not a message: nothing arrives to announce it.  It fires at the
end of a day on which the obligation saw no input, once per silent stretch, and only
while the case is still waiting on the supplier.
"""


@dataclass(frozen=True, order=True)
class LogicalTime:
    day: int
    slot: int


@dataclass(frozen=True)
class DomainEventPayload:
    event: MachineEvent
    caused_by_event_id: str | None


@dataclass(frozen=True)
class DayOpenPayload:
    day: int


@dataclass(frozen=True)
class ReportCutoffPayload:
    day: int


EventPayload: TypeAlias = DomainEventPayload | DayOpenPayload | ReportCutoffPayload


@dataclass(frozen=True)
class ScheduledEvent:
    sequence_no: int
    event_id: str
    time: LogicalTime
    event_class: EventClass
    obligation_id: str | None
    payload: EventPayload

    @property
    def day(self) -> int:
        return self.time.day

    @property
    def machine_event(self) -> MachineEvent:
        if not isinstance(self.payload, DomainEventPayload):
            raise TypeError(f"{self.event_id}: event is not a domain transition")
        return self.payload.event

    @property
    def caused_by_event_id(self) -> str | None:
        if not isinstance(self.payload, DomainEventPayload):
            return None
        return self.payload.caused_by_event_id


@dataclass(frozen=True)
class SlotBatch:
    """All independently delivered events sharing one logical day/slot."""

    time: LogicalTime
    events: tuple[ScheduledEvent, ...]

    def __post_init__(self) -> None:
        if not self.events:
            raise ValueError("slot batch cannot be empty")
        if any(event.time != self.time for event in self.events):
            raise ValueError("slot batch events must share one logical time")

    @property
    def first_sequence_no(self) -> int:
        return self.events[0].sequence_no

    @property
    def last_sequence_no(self) -> int:
        return self.events[-1].sequence_no


_CLASS_ORDER = {
    EventClass.DAY_OPEN: 0,
    EventClass.EMAIL: 1,
    EventClass.USER: 2,
    # The silence timer shares the cutoff slot but sorts ahead of it, so the report
    # request stays the last thing the agent sees on any day.
    EventClass.FOLLOW_UP: 3,
    EventClass.REPORT_CUTOFF: 4,
}


def event_sort_key(event: ScheduledEvent) -> tuple[int, int, int, str, str]:
    """Total order over the stream.

    Events tie-break on obligation before event id: the id is an opaque digest, so a
    replay that sees only public surfaces could never reproduce an order that depended
    on it.
    """

    return (
        event.time.day,
        event.time.slot,
        _CLASS_ORDER[event.event_class],
        event.obligation_id or "",
        event.event_id,
    )


def order_events(events: tuple[ScheduledEvent, ...]) -> tuple[ScheduledEvent, ...]:
    ordered = sorted(events, key=event_sort_key)
    return tuple(
        replace(event, sequence_no=sequence_no)
        for sequence_no, event in enumerate(ordered)
    )


def slot_batches(events: tuple[ScheduledEvent, ...]) -> tuple[SlotBatch, ...]:
    """Group an already ordered stream without imposing an execution topology."""
    result: list[SlotBatch] = []
    current_time: LogicalTime | None = None
    current: list[ScheduledEvent] = []
    for event in events:
        if current_time is not None and event.time < current_time:
            raise ValueError("slot_batches requires a nondecreasing event stream")
        if current_time is not None and event.time != current_time:
            result.append(SlotBatch(current_time, tuple(current)))
            current = []
        current_time = event.time
        current.append(event)
    if current_time is not None:
        result.append(SlotBatch(current_time, tuple(current)))
    return tuple(result)
