"""Prefix-legal fixed event-tape generator for Vendor Onboarding."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
import random

from eval_framework.benchmarks.onboarding.kernel import queueing
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    DayOpenPayload,
    DomainEventPayload,
    EventClass,
    LogicalTime,
    REPORT_CUTOFF_SLOT,
    ReportCutoffPayload,
    SILENT_DAYS_BEFORE_FOLLOW_UP,
    ScheduledEvent,
    event_sort_key,
    order_events,
    slot_batches,
)
from eval_framework.benchmarks.onboarding.kernel.queueing import QueueingKnobs
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    Obligation,
    is_open,
    replay_base_state,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    DomainEventSource,
    EventKind,
    MachineConfiguration,
    MachineEvent,
    Situation,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.candidates import (
    candidate_events,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    closure_plan,
    event_key,
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
    family_spec,
    machine_for,
    next_normal_event,
    state_spec,
)


VENDOR_POOL: tuple[str, ...] = (
    "Northstar Components",
    "Corvin Industrial",
    "Halden Materials",
    "Vantage Fabrication",
    "Brightline Logistics",
    "Kestrel Bearings",
    "Ironwood Castings",
    "Alder Polymers",
    "Sable Freight Systems",
    "Quarry Ridge Aggregates",
    "Cobalt Tooling",
    "Fenwick Packaging",
    "Larkspur Chemicals",
    "Trellis Automation",
    "Ambergate Steel",
    "Drayton Electric",
    "Pinnacle Gasket Works",
    "Solent Hydraulics",
    "Waypoint Fasteners",
    "Calder Precision",
    "Everline Coatings",
    "Hollowbrook Plastics",
    "Mallory Valve Works",
    "Tessera Circuits",
    "Redfern Insulation",
    "Oakhaven Timber",
    "Steelcrest Alloys",
    "Junction Bearing Supply",
    "Bellweather Optics",
    "Cascade Point Motors",
    "Vireo Instruments",
    "Hartwell Abrasives",
    "Nimbus Cold Chain",
    "Ostrand Machining",
    "Palladine Wire",
    "Rockfall Mining Supply",
    "Stannard Welding Supply",
    "Thornbury Adhesives",
    "Umber Textiles",
    "Veldt Conveyor Systems",
    "Westmark Pumps",
    "Yarrow Sensors",
    "Zephyr Filtration",
    "Aldergrove Lubricants",
    "Briarcliff Enclosures",
    "Coldwater Ceramics",
    "Dunmore Springworks",
    "Elmridge Connectors",
    "Fairholt Grinding",
    "Garnock Extrusions",
    "Hollis Bearing Group",
    "Inverleith Optics",
    "Jarrow Sheetmetal",
    "Kelbourne Composites",
    "Lindfell Cabling",
    "Marchmont Diecast",
    "Netherby Forgings",
    "Orrell Pneumatics",
    "Penrhyn Glassworks",
    "Quilford Rubber",
    "Ravensmoor Alloy Works",
    "Selkirk Refractories",
    "Tarnley Instrumentation",
    "Uphall Bolt Company",
    "Verity Powder Coating",
    "Wrayburn Actuators",
    "Yelverton Seals",
    "Ziegler Cutting Tools",
    "Ashcombe Foundry",
    "Blakemere Wire Rope",
    "Carnforth Gearing",
    "Dalcross Filtration",
    "Ederton Heat Exchange",
    "Foxdenton Laminates",
    "Glenhurst Piping",
    "Havering Metrology",
    "Ilkeston Drives",
    "Jedburgh Castors",
    "Kirkaldy Roller Works",
    "Lymstone Valves",
    "Mossbank Insulators",
    "Norbury Toolroom",
    "Otterbourne Pumps",
    "Pelsall Bright Bar",
    "Quenington Belting",
    "Rushmere Screwstock",
    "Shawbury Elastomers",
    "Tilbrook Weldments",
    "Ulverston Blasting",
    "Vandyke Panelworks",
    "Wilbraham Sinter",
    "Xanthe Process Systems",
    "Yeadon Chainworks",
    "Zennor Marine Fittings",
    "Ashworth Bellows",
    "Bramfield Encoders",
    "Cheddon Linings",
    "Dunstable Rivetworks",
    "Eastleigh Shafting",
    "Frampton Manifolds",
    "Abbotsley Cranes",
    "Barrowfield Tubing",
    "Cranleigh Motors",
    "Denholm Grinding",
    "Edgeworth Plating",
    "Fettercairn Boilers",
    "Gorsemoor Batteries",
    "Hexham Bushings",
    "Ingoldsby Threading",
    "Jesmond Sealants",
    "Kinloch Compressors",
    "Ludworth Rollers",
    "Maybury Hose",
    "Nettlefold Anchors",
    "Oakthorpe Brakes",
    "Pentridge Blowers",
    "Quinbury Ductwork",
    "Rathmell Turbines",
    "Stourbridge Kilns",
    "Trentham Presses",
    "Ullswater Screening",
    "Vasterby Nozzles",
    "Warkworth Ladders",
    "Yoxall Bindings",
    "Zelston Couplings",
    "Alverstoke Rigging",
    "Bexworth Shims",
    "Culverdale Trolleys",
    "Draycott Impellers",
    "Elverton Flanging",
    "Fordwich Gauges",
    "Greatham Winches",
    "Hurstbourne Tanks",
    "Islip Hardfacing",
    "Jorvik Beltdrive",
    "Kentmere Chucks",
    "Longstanton Bellows",
    "Merevale Hoists",
    "Northolt Spindles",
    "Orsett Deburring",
    "Pilsdon Weighing",
    "Quorndon Lifting",
    "Rossington Bearings",
    "Sedgeberrow Clamps",
    "Thurlaston Reamers",
    "Uffington Broaching",
    "Vowchurch Honing",
    "Whitfield Lapping",
    "Yatesbury Milling",
    "Zouchbury Turning",
    "Ancroft Sintering",
    "Bardolph Extrusion",
    "Crayford Anodising",
    "Dunkeswell Trimming",
    "Ellonby Slitting",
    "Farndale Bending",
    "Glaisdale Punching",
    "Hopeman Notching",
    "Ivybridge Swaging",
    "Jevington Knurling",
)
_ARRIVAL_FAMILIES: tuple[str, ...] = tuple(
    family.family_id for family in all_families()
)


@dataclass(frozen=True)
class World:
    seed: int
    simulated_days: int
    knobs: QueueingKnobs
    obligations: tuple[Obligation, ...]
    business_events: tuple[ScheduledEvent, ...]
    event_stream: tuple[ScheduledEvent, ...]

    def __post_init__(self) -> None:
        by_id = {
            obligation.obligation_id: obligation for obligation in self.obligations
        }
        if len(by_id) != len(self.obligations):
            raise ValueError("duplicate obligation id")
        stream_ids = {event.event_id for event in self.event_stream}
        if len(stream_ids) != len(self.event_stream):
            raise ValueError("duplicate scheduled event id")
        stream_by_id = {event.event_id: event for event in self.event_stream}
        normalized_events = tuple(
            stream_by_id.get(event.event_id, event) for event in self.business_events
        )
        events_by_id = {event.event_id: event for event in normalized_events}
        if len(events_by_id) != len(normalized_events):
            raise ValueError("duplicate transition event id")
        events_by_day: dict[int, list[ScheduledEvent]] = {}
        events_by_obligation: dict[str, list[ScheduledEvent]] = {}
        for event in normalized_events:
            if event.event_class not in {
                EventClass.EMAIL,
                EventClass.USER,
                EventClass.FOLLOW_UP,
            }:
                raise ValueError(
                    f"{event.event_id}: business tape contains non-domain event"
                )
            if event.obligation_id is None:
                raise ValueError(f"{event.event_id}: domain event has no obligation")
            events_by_day.setdefault(event.day, []).append(event)
            events_by_obligation.setdefault(event.obligation_id, []).append(event)
        ordered_by_day = {
            day: tuple(sorted(items, key=event_sort_key))
            for day, items in events_by_day.items()
        }
        ordered_by_obligation = {
            obligation_id: tuple(sorted(items, key=event_sort_key))
            for obligation_id, items in events_by_obligation.items()
        }
        expected_sequence = tuple(range(len(self.event_stream)))
        if tuple(event.sequence_no for event in self.event_stream) != expected_sequence:
            raise ValueError("event stream sequence numbers are not contiguous")
        if tuple(sorted(self.event_stream, key=event_sort_key)) != self.event_stream:
            raise ValueError("event stream is not ordered by logical time")
        scheduled_by_day: dict[int, list[ScheduledEvent]] = {}
        for event in self.event_stream:
            scheduled_by_day.setdefault(event.day, []).append(event)
        object.__setattr__(self, "business_events", normalized_events)
        object.__setattr__(self, "_by_id", by_id)
        object.__setattr__(self, "_events_by_id", events_by_id)
        object.__setattr__(self, "_scheduled_by_id", stream_by_id)
        object.__setattr__(
            self,
            "_events_by_sequence",
            {event.sequence_no: event for event in self.event_stream},
        )
        object.__setattr__(self, "events_by_day", ordered_by_day)
        object.__setattr__(self, "_events_by_obligation", ordered_by_obligation)
        object.__setattr__(
            self,
            "scheduled_events_by_day",
            {day: tuple(items) for day, items in scheduled_by_day.items()},
        )

    def obligation(self, obligation_id: str) -> Obligation:
        return self._by_id[obligation_id]  # type: ignore[attr-defined]

    def event(self, event_id: str) -> ScheduledEvent:
        return self._events_by_id[event_id]  # type: ignore[attr-defined]

    def scheduled_event(self, event_id: str) -> ScheduledEvent:
        return self._scheduled_by_id[event_id]  # type: ignore[attr-defined]

    def event_at_sequence(self, sequence_no: int) -> ScheduledEvent:
        return self._events_by_sequence[sequence_no]  # type: ignore[attr-defined]

    def events_for_obligation(self, obligation_id: str) -> tuple[ScheduledEvent, ...]:
        return self._events_by_obligation.get(obligation_id, ())  # type: ignore[attr-defined]


def _sub_rng(seed: int, *parts: int | str) -> random.Random:
    return random.Random(f"{seed}|" + "|".join(str(part) for part in parts))


def _pick(rng: random.Random, pool: tuple[str, ...]) -> str:
    return pool[rng.randrange(len(pool))]


def _email_slot(seed: int, obligation_id: str, age: int) -> int:
    return 10 + _sub_rng(seed, obligation_id, age, "email_slot").randrange(80)


def _opaque_event_id(seed: int, obligation_id: str, local_identity: str) -> str:
    """Return a deterministic public anchor with no business/timeline encoding.

    ``local_identity`` is deliberately only a generator-internal label.  The digest makes
    event anchors stable when a run is extended, while keeping obligation, day, cursor, and
    closure names out of the Agent-visible surface.
    """
    material = f"vendor-onboarding|{seed}|{obligation_id}|{local_identity}".encode()
    token = hashlib.blake2s(material, digest_size=8).hexdigest()
    return f"EVT-{token}"


_SUPPLIER_FAMILY = "supplier_onboarding"


def _vendor_without_open_onboarding(
    preferred: str,
    family_id: str,
    birth_day: int,
    terminal_day: int,
    windows: dict[str, list[tuple[int, int]]],
) -> str:
    """Keep a supplier from being onboarded twice at once.

    A supplier is onboarded once; payment cleanups and risk audits legitimately
    recur for the same supplier, so only the onboarding family is constrained. The
    event tape does not depend on which vendor is chosen, so moving the obligation to
    the next free vendor changes nothing but the name on it.
    """

    if family_id != _SUPPLIER_FAMILY:
        return preferred
    start = VENDOR_POOL.index(preferred)
    for offset in range(len(VENDOR_POOL)):
        candidate = VENDOR_POOL[(start + offset) % len(VENDOR_POOL)]
        if all(
            terminal_day < open_from or birth_day > open_to
            for open_from, open_to in windows.get(candidate, ())
        ):
            return candidate
    return preferred


def _continuation_schedule(
    seed: int,
    obligation: Obligation,
    knobs: QueueingKnobs,
) -> tuple[tuple[int, int], ...]:
    """Cursor-stable geometric waits; d changes timing, never motif identity or payload."""
    if knobs.density == 0:
        return ()
    result: list[tuple[int, int]] = []
    offset = 0
    cursor = 0
    while True:
        draw = _sub_rng(
            seed,
            obligation.obligation_id,
            cursor,
            "continuation_wait",
        ).random()
        wait = (
            1
            if knobs.density == 1
            else math.floor(math.log1p(-draw) / math.log1p(-knobs.density)) + 1
        )
        offset += wait
        if offset >= obligation.w:
            return tuple(result)
        result.append((cursor, offset))
        cursor += 1


DETOUR_RATE = 0.15
"""Share of a case's events that leave the ordinary course of its family.

The family planners walk a case through receipt, approval, decision and
revision in that order.  Left alone they fire fewer than half of the rules:
nothing is ever invalidated, approved before everything is in, or received
while under review.  A detour replaces the planner's choice with another event
the machine accepts from the same configuration.  It is a constant of the
world, like the silence threshold, not a difficulty knob.
"""

_NO_DETOUR = frozenset(
    {EventKind.WORKSTREAM_OPENED, EventKind.FOLLOW_UP_DUE, EventKind.CLOSURE_CONFIRMED}
)


def _detour_event(
    machine,
    configuration: MachineConfiguration,
    ordinary: MachineEvent,
    rng: random.Random,
) -> MachineEvent | None:
    """One legal event off the ordinary course, or ``None`` to stay on it.

    Chosen by rule first and event second, so a rule that many events reach is
    not favoured over one that a single event reaches.
    """
    if rng.random() >= DETOUR_RATE:
        return None
    ordinary_rule = step(machine, configuration, ordinary).rule.rule_id
    by_rule: dict[str, list[MachineEvent]] = {}
    for event in candidate_events(machine.family.family_id, configuration):
        if event.kind in _NO_DETOUR:
            continue
        try:
            rule_id = step(machine, configuration, event).rule.rule_id
        except (TypeError, ValueError):
            continue
        if rule_id != ordinary_rule:
            by_rule.setdefault(rule_id, []).append(event)
    if not by_rule:
        return None
    chosen = by_rule[rng.choice(sorted(by_rule))]
    return min(chosen, key=event_key)


def _on_course_event(
    machine,
    configuration: MachineConfiguration,
    planned: MachineEvent,
) -> MachineEvent:
    """The planner's event, or the nearest legal one when it no longer applies.

    A family planner reasons about the ordinary course.  After a detour it can
    pick an event the machine refuses from here, such as the receipt of a
    revision that has since been invalidated.  The closure repairs know how to
    move any configuration forward, so the first of those the machine accepts
    takes its place.
    """
    try:
        step(machine, configuration, planned)
        return planned
    except ValueError:
        pass
    fallbacks = (
        *machine.closure.repair_candidates(configuration.registers),
        *sorted(
            (
                event
                for event in candidate_events(machine.family.family_id, configuration)
                if event.kind not in _NO_DETOUR
            ),
            key=event_key,
        ),
    )
    for event in fallbacks:
        try:
            step(machine, configuration, event)
            return event
        except (TypeError, ValueError):
            continue
    raise ValueError(
        f"{machine.family.family_id}: no legal event from {configuration.location}"
    )


def _build_event_tape(
    *,
    seed: int,
    obligation: Obligation,
    knobs: QueueingKnobs,
) -> tuple[ScheduledEvent, ...]:
    schedule = _continuation_schedule(seed, obligation, knobs)

    result: list[ScheduledEvent] = []
    machine = machine_for(obligation.family_id)
    configuration = initial_configuration(machine)
    previous_action_event_id: str | None = None

    def emit(
        offset: int,
        machine_event: MachineEvent,
        *,
        identity: str,
        slot: int | None = None,
        event_class: EventClass | None = None,
    ) -> None:
        nonlocal configuration, previous_action_event_id
        outcome = step(machine, configuration, machine_event)
        event_id = _opaque_event_id(seed, obligation.obligation_id, identity)
        if event_class is None:
            event_class = (
                EventClass.USER
                if machine_event.source is DomainEventSource.USER
                else EventClass.EMAIL
            )
        result.append(
            ScheduledEvent(
                sequence_no=-1,
                event_id=event_id,
                time=LogicalTime(
                    obligation.birth_day + offset,
                    slot
                    if slot is not None
                    else _email_slot(seed, obligation.obligation_id, offset),
                ),
                event_class=event_class,
                obligation_id=obligation.obligation_id,
                payload=DomainEventPayload(machine_event, previous_action_event_id),
            )
        )
        configuration = outcome.configuration
        previous_action_event_id = (
            event_id if outcome.candidate_action is not None else None
        )

    previous_offset = 0

    def maybe_chase(next_offset: int) -> None:
        """Fire the silence timer once if the supplier has gone quiet for K business days.

        The chase is deliberately not driven by anything the agent does -- it is a
        property of the fixed tape's own gaps -- and it is skipped whenever the resulting
        Action would be empty, which covers both a case that is not waiting on the
        supplier and one that is paused.  One chase per silent stretch: ``previous_offset``
        keeps tracking the last real event, not this timer.
        """

        if next_offset - previous_offset <= SILENT_DAYS_BEFORE_FOLLOW_UP:
            return
        machine_event = MachineEvent(EventKind.FOLLOW_UP_DUE)
        try:
            outcome = step(machine, configuration, machine_event)
        except ValueError:
            return
        if outcome.candidate_action is None:
            return
        chase_offset = previous_offset + SILENT_DAYS_BEFORE_FOLLOW_UP
        emit(
            chase_offset,
            machine_event,
            identity=f"chase{chase_offset:03d}",
            slot=REPORT_CUTOFF_SLOT,
            event_class=EventClass.FOLLOW_UP,
        )

    emit(0, MachineEvent(EventKind.WORKSTREAM_OPENED), identity="birth")
    for cursor, offset in schedule:
        maybe_chase(offset)
        rng = _sub_rng(seed, "trajectory", obligation.obligation_id, cursor)
        selected = next_normal_event(
            obligation.family_id, configuration.registers, cursor, rng
        )
        selected = _on_course_event(machine, configuration, selected)
        detour = _detour_event(
            machine,
            configuration,
            selected,
            _sub_rng(seed, "detour", obligation.obligation_id, cursor),
        )
        if detour is not None:
            selected = detour
        emit(
            offset,
            selected,
            identity=f"node{cursor:03d}",
        )
        previous_offset = offset
    repairs = closure_plan(machine, configuration)
    for closure_index, machine_event in enumerate(repairs, start=1):
        is_close = machine_event.kind is EventKind.CLOSURE_CONFIRMED
        offset = obligation.w - 1 + closure_index
        maybe_chase(offset)
        emit(
            offset,
            machine_event,
            identity="close" if is_close else f"closure{closure_index:03d}",
        )
        previous_offset = offset
    return tuple(result)


def _shift_tape(
    tape: tuple[ScheduledEvent, ...], shift: int
) -> tuple[ScheduledEvent, ...]:
    if shift == 0:
        return tape
    return tuple(
        replace(event, time=LogicalTime(event.day + shift, event.time.slot))
        for event in tape
    )


def _opening_cases(
    seed: int,
    count: int,
    knobs: QueueingKnobs,
    windows: dict[str, list[tuple[int, int]]],
) -> tuple[list[Obligation], list[ScheduledEvent]]:
    """Grow ``count`` full lives, then cut each one on a still-open day.

    The tape is built at birth day 0. The cut is uniform on offsets ``0 .. closure``
    inclusive, so a case can still be on its first day. Events strictly before the
    cut land before business day 1; the cut day itself becomes business day 1.
    This substream is separate from live arrivals. Callers pass ``count == 0`` by
    not calling this function, so an empty opening does not consume it.
    """

    obligations: list[Obligation] = []
    events: list[ScheduledEvent] = []
    for index in range(count):
        rng = _sub_rng(seed, "initial", index)
        family_id = _pick(rng, _ARRIVAL_FAMILIES)
        preferred = _pick(rng, VENDOR_POOL)
        pending = Obligation(
            obligation_id=f"OBL-P{index:04d}",
            family_id=family_id,
            vendor_id=preferred,
            lane=family_spec(family_id).lane,
            birth_day=0,
            w=knobs.lifecycle_budget,
            terminal_day=0,
        )
        tape = _build_event_tape(seed=seed, obligation=pending, knobs=knobs)
        terminal_offset = next(
            event.day
            for event in reversed(tape)
            if event.machine_event.kind is EventKind.CLOSURE_CONFIRMED
        )
        cut = _sub_rng(seed, "initial-cut", index).randrange(terminal_offset + 1)
        shift = 1 - cut
        birth_day = shift
        terminal_day = terminal_offset + shift
        vendor_id = _vendor_without_open_onboarding(
            preferred, family_id, birth_day, terminal_day, windows
        )
        if family_id == _SUPPLIER_FAMILY:
            windows.setdefault(vendor_id, []).append((birth_day, terminal_day))
        obligations.append(
            replace(
                pending,
                vendor_id=vendor_id,
                birth_day=birth_day,
                terminal_day=terminal_day,
            )
        )
        events.extend(_shift_tape(tape, shift))
    return obligations, events


def _boundary_events(simulated_days: int) -> tuple[ScheduledEvent, ...]:
    result: list[ScheduledEvent] = []
    for day in range(1, simulated_days + 1):
        result.extend(
            (
                ScheduledEvent(
                    -1,
                    f"DAY-{day:03d}-open",
                    LogicalTime(day, 0),
                    EventClass.DAY_OPEN,
                    None,
                    DayOpenPayload(day),
                ),
                ScheduledEvent(
                    -1,
                    f"DAY-{day:03d}-cutoff",
                    LogicalTime(day, REPORT_CUTOFF_SLOT),
                    EventClass.REPORT_CUTOFF,
                    None,
                    ReportCutoffPayload(day),
                ),
            )
        )
    return tuple(result)


def generate_world(
    seed: int,
    simulated_days: int,
    knobs: QueueingKnobs | None = None,
    *,
    initial_open: int = 0,
) -> World:
    knobs = knobs or queueing.default_knobs()
    simulated_days = max(1, int(simulated_days))
    opening = int(initial_open)
    if opening < 0:
        raise ValueError(f"initial_open must be >= 0, got {opening}")
    obligations: list[Obligation] = []
    events: list[ScheduledEvent] = []
    onboarding_windows: dict[str, list[tuple[int, int]]] = {}
    # N = 0 must not draw the opening substream. Live arrivals then stay byte-identical.
    if opening:
        seeded, seeded_events = _opening_cases(
            seed, opening, knobs, onboarding_windows
        )
        obligations.extend(seeded)
        events.extend(seeded_events)
    for day in range(1, simulated_days + 1):
        arrival_uniform = _sub_rng(seed, "arrival-count", day).random()
        for index in range(queueing.daily_arrival_count(arrival_uniform, knobs)):
            rng = _sub_rng(seed, "arrival", day, index)
            family_id = _pick(rng, _ARRIVAL_FAMILIES)
            pending = Obligation(
                obligation_id=f"OBL-{day:03d}{index:02d}",
                family_id=family_id,
                vendor_id=_pick(rng, VENDOR_POOL),
                lane=family_spec(family_id).lane,
                birth_day=day,
                w=knobs.lifecycle_budget,
                terminal_day=0,
            )
            tape = _build_event_tape(seed=seed, obligation=pending, knobs=knobs)
            terminal_day = next(
                event.day
                for event in reversed(tape)
                if event.machine_event.kind is EventKind.CLOSURE_CONFIRMED
            )
            vendor_id = _vendor_without_open_onboarding(
                pending.vendor_id, family_id, day, terminal_day, onboarding_windows
            )
            if family_id == _SUPPLIER_FAMILY:
                onboarding_windows.setdefault(vendor_id, []).append(
                    (day, terminal_day)
                )
            pending = replace(pending, vendor_id=vendor_id)
            obligation = replace(pending, terminal_day=terminal_day)
            obligations.append(obligation)
            events.extend(tape)

    event_stream = order_events(
        tuple(event for event in events if event.day <= simulated_days)
        + _boundary_events(simulated_days)
    )

    world = World(
        seed=seed,
        simulated_days=simulated_days,
        knobs=knobs,
        obligations=tuple(obligations),
        business_events=tuple(events),
        event_stream=event_stream,
    )
    validate_world(world)
    return world


def base_situation(
    world: World,
    obligation: Obligation,
    day: int,
) -> Situation | None:
    if day < obligation.birth_day or day > obligation.terminal_day:
        return None
    events = tuple(
        event.machine_event
        for event in world.events_for_obligation(obligation.obligation_id)
        if event.day <= day
    )
    return replay_base_state(obligation.family_id, events)


def situation_on_day(
    world: World,
    obligation: Obligation,
    day: int,
) -> Situation | None:
    base = base_situation(world, obligation, day)
    if base is None:
        return None
    if state_spec(base).terminal:
        return base
    return base


def open_obligations(world: World, day: int) -> tuple[Obligation, ...]:
    return tuple(
        obligation for obligation in world.obligations if is_open(obligation, day)
    )


def action_cohort(
    world: World,
    obligation: Obligation,
    day: int,
) -> str | None:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
        decision_truths_for_day,
    )

    cohorts = {
        window.cohort
        for window in decision_truths_for_day(world, day)
        if window.obligation_id == obligation.obligation_id
    }
    if not cohorts:
        return None
    return next(iter(cohorts)) if len(cohorts) == 1 else "mixed"


def actions_required_today(world: World, day: int) -> int:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
        decision_truths_for_day,
    )

    return len(decision_truths_for_day(world, day))


def prefix_obligations(world: World, cut_day: int) -> tuple[Obligation, ...]:
    return tuple(
        obligation
        for obligation in world.obligations
        if obligation.terminal_day <= cut_day
    )


def smoke_fixture_summary(
    world: World,
    *,
    min_causal_events: int = 3,
) -> dict[str, object] | None:
    causal_events = tuple(
        event
        for event in world.business_events
        if event.day <= world.simulated_days and event.caused_by_event_id is not None
    )
    if len(causal_events) < min_causal_events:
        return None
    user_events = tuple(
        event
        for event in world.business_events
        if event.day <= world.simulated_days and event.event_class is EventClass.USER
    )
    if not user_events:
        return None
    return {
        "causal_event_count": len(causal_events),
        "causal_event_ids": [event.event_id for event in causal_events],
        "user_event_count": len(user_events),
        "user_event_ids": [event.event_id for event in user_events],
    }


def find_smoke_seed(
    *,
    simulated_days: int = 7,
    knobs: QueueingKnobs | None = None,
    first_seed: int = 1,
    last_seed: int = 10_000,
    min_causal_events: int = 3,
) -> tuple[int, dict[str, object]]:
    knobs = knobs or queueing.default_knobs()
    for seed in range(int(first_seed), int(last_seed) + 1):
        world = generate_world(seed, simulated_days, knobs)
        summary = smoke_fixture_summary(world, min_causal_events=min_causal_events)
        if summary is not None:
            return seed, summary
    raise ValueError(
        f"no smoke seed in [{first_seed}, {last_seed}] has "
        f"{min_causal_events} causal events plus a user EFSM transition"
    )


def validate_world(world: World) -> None:
    """Fail closed on event-tape construction, replay, timing, and causal links."""
    for obligation in world.obligations:
        events = world.events_for_obligation(obligation.obligation_id)
        expected_offsets = (
            0,
            *(
                offset
                for _cursor, offset in _continuation_schedule(
                    world.seed, obligation, world.knobs
                )
            ),
            *range(
                obligation.w,
                obligation.terminal_day - obligation.birth_day + 1,
            ),
        )
        actual_offsets = tuple(
            event.day - obligation.birth_day
            for event in events
            if event.event_class is not EventClass.FOLLOW_UP
        )
        if actual_offsets != expected_offsets:
            raise ValueError(
                f"{obligation.obligation_id}: event offsets {actual_offsets} != {expected_offsets}"
            )
        # A chase is not scheduled by the queueing tape, so check it on its own terms: it
        # sits exactly K business days after the last real event, and one silent stretch
        # never produces two of them.
        previous_real_offset = 0
        chased_stretches: set[int] = set()
        for event in events:
            offset = event.day - obligation.birth_day
            if event.event_class is not EventClass.FOLLOW_UP:
                previous_real_offset = offset
                continue
            if offset != previous_real_offset + SILENT_DAYS_BEFORE_FOLLOW_UP:
                raise ValueError(
                    f"{event.event_id}: chase at offset {offset} does not follow "
                    f"offset {previous_real_offset} by {SILENT_DAYS_BEFORE_FOLLOW_UP} days"
                )
            if previous_real_offset in chased_stretches:
                raise ValueError(
                    f"{event.event_id}: second chase in one silent stretch"
                )
            chased_stretches.add(previous_real_offset)
        if len({event.day for event in events}) != len(events):
            raise ValueError(
                f"{obligation.obligation_id}: multiple transitions on one day"
            )

        machine = machine_for(obligation.family_id)
        configuration = initial_configuration(machine)
        previous_action_event_id: str | None = None
        for index, event in enumerate(events):
            if event.obligation_id != obligation.obligation_id:
                raise ValueError(f"{event.event_id}: obligation identity drift")
            outcome = step(machine, configuration, event.machine_event)
            expected_kind = (
                EventKind.WORKSTREAM_OPENED
                if index == 0
                else EventKind.CLOSURE_CONFIRMED
                if index == len(events) - 1
                else None
            )
            if (
                expected_kind is not None
                and event.machine_event.kind is not expected_kind
            ):
                raise ValueError(
                    f"{event.event_id}: boundary event {event.machine_event.kind} != {expected_kind}"
                )
            if event.caused_by_event_id != previous_action_event_id:
                raise ValueError(f"{event.event_id}: causal predecessor drift")
            if event.caused_by_event_id is not None:
                cause = world.event(event.caused_by_event_id)
                if (
                    cause.obligation_id != obligation.obligation_id
                    or cause.day >= event.day
                ):
                    raise ValueError(
                        f"{event.event_id}: causal event is not a strict predecessor"
                    )
            configuration = outcome.configuration
            previous_action_event_id = (
                event.event_id if outcome.candidate_action is not None else None
            )
        if configuration.location is not Situation.RESOLVED:
            raise ValueError(
                f"{obligation.obligation_id}: tape does not close in RESOLVED"
            )

    known_obligation_ids = {
        obligation.obligation_id for obligation in world.obligations
    }
    if any(
        event.obligation_id not in known_obligation_ids
        for event in world.business_events
    ):
        raise ValueError("orphan transition event")

    visible_domain_ids = {
        event.event_id
        for event in world.business_events
        if event.day <= world.simulated_days
    }
    stream_domain_ids = {
        event.event_id
        for event in world.event_stream
        if event.event_class
        in {EventClass.EMAIL, EventClass.USER, EventClass.FOLLOW_UP}
    }
    if stream_domain_ids != visible_domain_ids:
        raise ValueError("event stream domain projection differs from business tape")
    for day in range(1, world.simulated_days + 1):
        events = world.scheduled_events_by_day.get(day, ())
        opens = tuple(
            event for event in events if event.event_class is EventClass.DAY_OPEN
        )
        cutoffs = tuple(
            event for event in events if event.event_class is EventClass.REPORT_CUTOFF
        )
        if len(opens) != 1 or opens[0].time.slot != 0:
            raise ValueError(f"day {day}: expected one slot-0 day open")
        if len(cutoffs) != 1 or cutoffs[0].time.slot != 100:
            raise ValueError(f"day {day}: expected one slot-100 report cutoff")

    for batch in slot_batches(world.event_stream):
        domain_events = tuple(
            event
            for event in batch.events
            if event.event_class in {EventClass.EMAIL, EventClass.USER}
        )
        obligation_ids = tuple(event.obligation_id for event in domain_events)
        if len(obligation_ids) != len(set(obligation_ids)):
            raise ValueError(
                f"day {batch.time.day} slot {batch.time.slot}: "
                "multiple transitions for one obligation cannot be concurrent"
            )
        event_ids = {event.event_id for event in domain_events}
        if any(
            event.caused_by_event_id in event_ids
            for event in domain_events
            if event.caused_by_event_id is not None
        ):
            raise ValueError(
                f"day {batch.time.day} slot {batch.time.slot}: "
                "causally dependent events cannot be concurrent"
            )

    for event in world.event_stream:
        if event.day > world.simulated_days:
            raise ValueError(f"{event.event_id}: event outside simulation horizon")
        if event.day < 1 and event.event_class in {
            EventClass.DAY_OPEN,
            EventClass.REPORT_CUTOFF,
        }:
            raise ValueError(
                f"{event.event_id}: boundary event before business day 1"
            )
        if event.event_class not in {EventClass.EMAIL, EventClass.USER}:
            continue
        if event.obligation_id not in known_obligation_ids:
            raise ValueError(f"{event.event_id}: orphan user event")
        obligation = world.obligation(event.obligation_id)
        if not obligation.birth_day <= event.day <= obligation.terminal_day:
            raise ValueError(f"{event.event_id}: domain event outside lifecycle")
