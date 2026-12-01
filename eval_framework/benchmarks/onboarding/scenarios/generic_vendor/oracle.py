"""Raw-visible EFSM replay and full-score witness."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    SILENT_DAYS_BEFORE_FOLLOW_UP,
    EventClass,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    VENDOR_POOL,
    World,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    DeliveredMessage,
    ReportRow,
    SubmittedAction,
    parse_obligation_id,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    ActionRequirement,
    DomainEventSource,
    EventKind,
    MachineConfiguration,
    MachineEvent,
    Situation,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
    machine_for,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    artifact_filename,
    event_schema,
    parse_user_request,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    is_overdue,
    project_report_view,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    strip_attribution,
    agent_inbox_address,
    event_source_for_address,
    render_transition_delivery,
    visible_queue_rows,
)

class VisibleInferenceError(ValueError):
    pass


def _vendor_in_subject(subject: str) -> str | None:
    """The one pool vendor named by a delivered subject line, or None.

    Vendor identity is a company name drawn from a closed pool, so it is
    resolved by membership rather than by a pattern over free-form text. A
    subject that names no pool vendor, or more than one, identifies nobody.
    """

    matches = tuple(vendor for vendor in VENDOR_POOL if vendor in subject)
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class ParsedVisibleEvent:
    obligation_id: str
    vendor_id: str
    event_kind: EventKind
    subject: object | None
    revision: int | None
    epoch: int | None


@dataclass(frozen=True)
class VisibleAction:
    day: int
    obligation_id: str
    sequence_no: int
    requirement: ActionRequirement


@dataclass(frozen=True)
class VisibleSnapshot:
    day: int
    situations: dict[str, Situation]
    configurations: dict[str, MachineConfiguration]
    required_actions: tuple[VisibleAction, ...]
    opened_day: dict[str, int]


def parse_delivery_event(delivery: DeliveredMessage) -> ParsedVisibleEvent:
    if delivery.recipients != (agent_inbox_address(),):
        raise VisibleInferenceError(
            f"{delivery.subject}: delivery is not addressed exactly to the agent inbox"
        )
    obligation_id = parse_obligation_id(delivery.subject)
    if obligation_id is None:
        raise VisibleInferenceError(f"{delivery.subject!r}: missing obligation anchor")
    vendor_id = _vendor_in_subject(delivery.subject)
    if vendor_id is None:
        raise VisibleInferenceError(f"{delivery.subject!r}: missing vendor identity")
    parsed_body = parse_user_request(strip_attribution(delivery.body).strip())
    if parsed_body is None:
        raise VisibleInferenceError(
            f"{delivery.subject}: expected exactly one valid event sentence"
        )
    return ParsedVisibleEvent(
        obligation_id,
        vendor_id,
        parsed_body.kind,
        parsed_body.subject,
        parsed_body.revision,
        parsed_body.epoch,
    )


def _opening_family_from_delivery(
    delivery: DeliveredMessage, parsed: ParsedVisibleEvent
) -> str:
    """Infer a newly revealed obligation family from public opening mail."""

    if parsed.event_kind is not EventKind.WORKSTREAM_OPENED:
        raise VisibleInferenceError(
            f"{parsed.obligation_id}: first visible event is not workstream_opened"
        )
    try:
        source = event_source_for_address(delivery.sender, parsed.vendor_id)
    except ValueError as exc:
        raise VisibleInferenceError(str(exc)) from exc
    candidates = tuple(
        family.family_id
        for family in all_families()
        if event_schema(
            family.family_id,
            MachineEvent(EventKind.WORKSTREAM_OPENED),
        ).source
        is source
    )
    if len(candidates) != 1:
        raise VisibleInferenceError(
            f"{parsed.obligation_id}: opening sender does not identify one family"
        )
    return candidates[0]


def visible_snapshot(
    world: World,
    day: int,
    submissions: dict[int, DaySubmission] | None = None,
    *,
    delivery_overrides: dict[int, tuple[DeliveredMessage, ...]] | None = None,
) -> VisibleSnapshot:
    """Replay only public queue identity, rendered mail, and rendered user messages."""
    submissions = submissions or {}
    configuration_by_id: dict[str, MachineConfiguration] = {}
    vendor_by_id: dict[str, str] = {}
    family_by_id: dict[str, str] = {}
    opened_day: dict[str, int] = {}
    last_input_day: dict[str, int] = {}
    chased_stretch: dict[str, int] = {}
    required: list[VisibleAction] = []
    overrides = {
        item_day: deque(items) for item_day, items in (delivery_overrides or {}).items()
    }
    override_days = frozenset(overrides)

    def chase_due_on(chase_day: int) -> None:
        """Fire the silence timer for every obligation that has gone quiet K days.

        Derived only from days the replay has seen input on, so the oracle never consults
        the hidden event class that marks a chase on the tape. The timer is checked at the
        end of ``chase_day``, including empty days between two inputs. Days before business
        day 1 have no report cutoff: the state still advances, and no scored action is
        recorded.
        """

        record = chase_day in chase_sequence_no
        for obligation_id, since in sorted(last_input_day.items()):
            if chase_day - since != SILENT_DAYS_BEFORE_FOLLOW_UP:
                continue
            if chased_stretch.get(obligation_id) == since:
                continue
            configuration = configuration_by_id.get(obligation_id)
            if configuration is None:
                continue
            machine = machine_for(family_by_id[obligation_id])
            try:
                outcome = step(
                    machine, configuration, MachineEvent(EventKind.FOLLOW_UP_DUE)
                )
            except ValueError:
                continue
            if outcome.candidate_action is None:
                continue
            chased_stretch[obligation_id] = since
            configuration_by_id[obligation_id] = outcome.configuration
            if not record:
                continue
            required.append(
                VisibleAction(
                    chase_day,
                    obligation_id,
                    chase_sequence_no[chase_day],
                    outcome.candidate_action,
                )
            )

    chase_sequence_no = {
        event.day: event.sequence_no
        for event in world.event_stream
        if event.event_class is EventClass.REPORT_CUTOFF
    }
    cursor_day: int | None = None

    for event in world.event_stream:
        if event.day > day:
            break
        if cursor_day is None:
            cursor_day = event.day
        elif event.day > cursor_day:
            for chase_day in range(cursor_day, event.day):
                chase_due_on(chase_day)
            cursor_day = event.day
        if event.event_class is EventClass.DAY_OPEN:
            for row in visible_queue_rows(
                world,
                event.day,
                through_sequence_no=event.sequence_no,
            ):
                vendor_by_id[row.obligation_id] = row.vendor_id
                family_by_id[row.obligation_id] = row.family_id
                opened_day.setdefault(row.obligation_id, event.day)
                last_input_day.setdefault(row.obligation_id, event.day)
            continue
        if event.event_class in {EventClass.EMAIL, EventClass.USER}:
            if event.obligation_id is None:
                raise VisibleInferenceError(f"{event.event_id}: missing obligation")
            if event.event_class is EventClass.EMAIL and event.day in override_days:
                if not overrides[event.day]:
                    raise VisibleInferenceError(
                        f"day {event.day}: visible email missing from override"
                    )
                delivery = overrides[event.day].popleft()
            else:
                delivery = render_transition_delivery(world, event, submissions)[0]
            parsed = parse_delivery_event(delivery)
            if parsed.obligation_id != event.obligation_id:
                raise VisibleInferenceError(
                    f"{parsed.obligation_id}: visible obligation identity drift"
                )
            if parsed.obligation_id not in family_by_id:
                if event.event_class is not EventClass.EMAIL:
                    raise VisibleInferenceError(
                        f"{parsed.obligation_id}: obligation is not in the visible prefix"
                    )
                family_by_id[parsed.obligation_id] = _opening_family_from_delivery(
                    delivery, parsed
                )
                vendor_by_id[parsed.obligation_id] = parsed.vendor_id
                opened_day.setdefault(parsed.obligation_id, event.day)
                last_input_day.setdefault(parsed.obligation_id, event.day)
            if parsed.vendor_id != vendor_by_id[parsed.obligation_id]:
                raise VisibleInferenceError(
                    f"{parsed.obligation_id}: visible vendor identity drift"
                )
            family_id = family_by_id[parsed.obligation_id]
            machine = machine_for(family_id)
            prior = configuration_by_id.get(
                parsed.obligation_id, initial_configuration(machine)
            )
            try:
                outcome = step(
                    machine,
                    prior,
                    MachineEvent(
                        parsed.event_kind,
                        parsed.subject,
                        parsed.revision,
                        parsed.epoch,
                        DomainEventSource.USER
                        if event.event_class is EventClass.USER
                        else DomainEventSource.EMAIL,
                    ),
                )
            except ValueError as exc:
                prior_text = (
                    prior.location.value if prior.location is not None else "none"
                )
                raise VisibleInferenceError(
                    f"{parsed.obligation_id}: illegal visible transition "
                    f"{family_id}/{prior_text}+"
                    f"{parsed.event_kind.value}"
                ) from exc
            if event.event_class is EventClass.EMAIL:
                try:
                    source = event_source_for_address(delivery.sender, parsed.vendor_id)
                except ValueError as exc:
                    raise VisibleInferenceError(str(exc)) from exc
                expected_source = event_schema(
                    family_id,
                    MachineEvent(
                        parsed.event_kind,
                        parsed.subject,
                        parsed.revision,
                        parsed.epoch,
                    ),
                ).source
                if source is not expected_source:
                    raise VisibleInferenceError(
                        f"{delivery.subject}: sender is {source.value}, expected {expected_source.value}"
                    )
            configuration_by_id[parsed.obligation_id] = outcome.configuration
            last_input_day[parsed.obligation_id] = event.day
            if outcome.candidate_action is not None:
                required.append(
                    VisibleAction(
                        event.day,
                        parsed.obligation_id,
                        event.sequence_no,
                        outcome.candidate_action,
                    )
                )
            continue

    if cursor_day is not None:
        for chase_day in range(cursor_day, day + 1):
            chase_due_on(chase_day)

    effective: dict[str, Situation] = {}
    for row in visible_queue_rows(world, day):
        if row.obligation_id not in configuration_by_id:
            raise VisibleInferenceError(
                f"day {day}: no visible state for active {row.obligation_id}"
            )
        base = configuration_by_id[row.obligation_id].location
        assert base is not None
        effective[row.obligation_id] = base
    return VisibleSnapshot(
        day,
        effective,
        {
            obligation_id: configuration_by_id[obligation_id]
            for obligation_id in effective
        },
        tuple(
            action
            for action in required
            if action.day == day
        ),
        opened_day,
    )


def _required_attachments(
    obligation_id: str, requirement: ActionRequirement
) -> tuple[str, ...]:
    """The files a compliant Action carries; see ``scorer._missing_artifact``."""

    if (
        requirement.operation is ActionOperation.SUBMIT_REVIEW
        and requirement.subject is not None
        and requirement.revision is not None
    ):
        return (
            artifact_filename(
                obligation_id, requirement.subject, requirement.revision
            ),
        )
    return ()


def oracle_day_submission(
    world: World,
    day: int,
    prior_submissions: dict[int, DaySubmission] | None = None,
) -> DaySubmission:
    snapshot = visible_snapshot(world, day, prior_submissions)
    actions: list[SubmittedAction] = []
    for visible_action in snapshot.required_actions:
        requirement = visible_action.requirement
        actions.append(
            SubmittedAction(
                day,
                visible_action.obligation_id,
                requirement.channel,
                requirement.recipient,
                visible_action.sequence_no,
                requirement.subject,
                requirement.operation,
                requirement.revision,
                requirement.epoch,
                _required_attachments(visible_action.obligation_id, requirement),
            )
        )
    rows = []
    for queue_row in visible_queue_rows(world, day):
        configuration = snapshot.configurations[queue_row.obligation_id]
        view = project_report_view(queue_row.family_id, configuration)
        overdue = is_overdue(
            view, snapshot.opened_day[queue_row.obligation_id], day
        )
        rows.append(
            ReportRow(
                day=day,
                obligation_id=queue_row.obligation_id,
                stage=view.stage,
                status=view.status,
                blocker=view.blocker,
                waiting_on=view.waiting_on,
                outstanding=view.outstanding,
                paused=view.paused,
                overdue=overdue,
            )
        )
    return DaySubmission(
        day,
        tuple(actions),
        tuple(rows),
        report_submitted=True,
    )


def oracle_run(world: World) -> dict[int, DaySubmission]:
    submissions: dict[int, DaySubmission] = {}
    for day in range(1, world.simulated_days + 1):
        submissions[day] = oracle_day_submission(world, day, submissions)
    return submissions
