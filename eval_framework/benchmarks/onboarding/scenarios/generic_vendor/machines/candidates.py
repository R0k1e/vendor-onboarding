"""Every event a case could legally receive next, as far as its registers show.

The single-rule witnesses enumerate these to reach every rule, and the tape
generator samples from them so that a case does not only ever follow the
ordinary course its family planner lays out.
"""

from __future__ import annotations

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    event_schema,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    DomainEventSource,
    EventKind,
    FactSubject,
    MachineConfiguration,
    MachineEvent,
)


def candidate_events(
    family_id: str, configuration: MachineConfiguration
) -> tuple[MachineEvent, ...]:
    subjects = tuple(
        subject
        for subject in FactSubject
        if any(
            subject in schema.subjects
            for kind in (
                EventKind.FACT_RECEIVED,
                EventKind.FACT_APPROVED,
                EventKind.FACT_INVALIDATED,
                EventKind.REQUIREMENT_REVISED,
            )
            for schema in (event_schema(family_id, MachineEvent(kind, subject)),)
        )
    )
    if configuration.location is None:
        return (MachineEvent(EventKind.WORKSTREAM_OPENED),)

    registers = configuration.registers
    review_epoch = int(getattr(registers, "review_epoch"))
    events: list[MachineEvent] = []
    for subject in subjects:
        state = getattr(registers, subject.value)
        next_revision = min(20, max(state.required, state.received, state.approved) + 1)
        for revision in {state.required, next_revision}:
            events.append(
                MachineEvent(EventKind.FACT_RECEIVED, subject, revision, review_epoch)
            )
        for revision in {
            state.required,
            max(state.required, state.received),
            next_revision,
        }:
            events.append(
                MachineEvent(EventKind.FACT_APPROVED, subject, revision, review_epoch)
            )
        for revision in (
            {
                state.required,
                state.received,
                state.approved,
            }
            - state.invalidated
            - {0}
        ):
            events.append(
                MachineEvent(
                    EventKind.FACT_INVALIDATED, subject, revision, review_epoch
                )
            )
        if state.required < 20 and review_epoch < 20:
            events.append(
                MachineEvent(
                    EventKind.REQUIREMENT_REVISED,
                    subject,
                    state.required + 1,
                    review_epoch + 1,
                )
            )

    settled = next(
        (
            int(getattr(registers, name))
            for name in ("submitted_epoch", "completed_epoch", "exception_epoch")
            if hasattr(registers, name)
        ),
        review_epoch,
    )
    decision_epoch = (
        review_epoch if settled != review_epoch else min(20, review_epoch + 1)
    )
    events.append(MachineEvent(EventKind.INTERNAL_DECISION, epoch=decision_epoch))
    control_kind = (
        EventKind.RESUME_REQUESTED
        if bool(getattr(registers, "paused"))
        else EventKind.PAUSE_REQUESTED
    )
    events.append(
        MachineEvent(
            control_kind,
            epoch=review_epoch,
            source=DomainEventSource.USER,
        )
    )
    events.append(MachineEvent(EventKind.FOLLOW_UP_DUE))
    events.append(MachineEvent(EventKind.CLOSURE_CONFIRMED))
    return tuple(events)
