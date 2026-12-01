"""Supplier-onboarding versioned EFSM and normal-prefix planner."""

from random import Random

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.action_expressions import (
    StaleEpochOrEventAction,
    FollowUpAction,
    SuppressWhilePaused,
    VersionedBundleAction,
)
from eval_framework.benchmarks.onboarding.kernel.expressions import (
    ClosureReady,
    EventSubjectEquals,
    InvalidateEventRevision,
    SetVersionFromEvent,
    SetEpochFromEvent,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.closure_expressions import (
    VersionedClosure,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    Blocker,
    DomainEventSource,
    EventKind,
    FactSubject,
    FamilyMachineSpec,
    FamilySpec,
    Lane,
    MachineEvent,
    RecipientClass,
    RegisterSpec,
    Situation,
    StateSpec,
    Status,
    SupplierRegisters,
    TransitionRole,
    VersionState,
    Channel,
    transition,
)
from eval_framework.benchmarks.onboarding.kernel.expressions import SetValue
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.location_expressions import (
    VersionedBundleLocation,
)

_FAMILY = "supplier_onboarding"
_SUBJECTS = (
    FactSubject.IDENTITY_ARTIFACT,
    FactSubject.BANK_ARTIFACT,
)
_BUNDLE = SuppressWhilePaused(
    VersionedBundleAction(
        _SUBJECTS,
        RecipientClass.PROCUREMENT_INTERNAL,
        "review_epoch",
        submitted_epoch_register="submitted_epoch",
    )
)
_LOCATION = VersionedBundleLocation(
    _SUBJECTS,
    Situation.SUP_FOLLOWUP_DUE,
    Situation.SUP_INTERNAL_REVIEW,
    Situation.SUP_PROGRESSION,
    submitted_epoch_register="submitted_epoch",
    epoch_register="review_epoch",
)
_CLOSURE = VersionedClosure(_SUBJECTS, "review_epoch", "submitted_epoch")

STATES = (
    StateSpec(
        Situation.SUP_FOLLOWUP_DUE, Status.WAITING_SUPPLIER, Blocker.FOLLOWUP_DUE
    ),
    StateSpec(
        Situation.SUP_INTERNAL_REVIEW, Status.WAITING_INTERNAL, Blocker.INTERNAL_REVIEW
    ),
    StateSpec(Situation.SUP_PROGRESSION, Status.WAITING_INTERNAL, Blocker.NONE),
    StateSpec(Situation.RESOLVED, Status.COMPLETED, Blocker.NONE, terminal=True),
)


def _continuations() -> tuple:
    rows = []
    for state in (
        Situation.SUP_FOLLOWUP_DUE,
        Situation.SUP_INTERNAL_REVIEW,
        Situation.SUP_PROGRESSION,
    ):
        for subject in _SUBJECTS:
            rows.extend(
                (
                    transition(
                        _FAMILY,
                        state,
                        EventKind.FACT_RECEIVED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        _BUNDLE,
                        guard=EventSubjectEquals(subject),
                        updates=(SetVersionFromEvent(subject.value, "received"),),
                        variant=f"{subject.value}_received",
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.FACT_APPROVED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        _BUNDLE,
                        guard=EventSubjectEquals(subject),
                        updates=(
                            SetVersionFromEvent(subject.value, "received"),
                            SetVersionFromEvent(subject.value, "approved"),
                        ),
                        variant=f"{subject.value}_approved",
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.REQUIREMENT_REVISED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        SuppressWhilePaused(
                            StaleEpochOrEventAction(
                                "submitted_epoch",
                                "review_epoch",
                                RecipientClass.PROCUREMENT_INTERNAL,
                            ),
                        ),
                        guard=EventSubjectEquals(subject),
                        updates=(
                            SetVersionFromEvent(subject.value, "required"),
                            SetEpochFromEvent("review_epoch"),
                        ),
                        variant=f"{subject.value}_revised",
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.FACT_INVALIDATED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        _BUNDLE,
                        guard=EventSubjectEquals(subject),
                        updates=(InvalidateEventRevision(subject.value),),
                        variant=f"{subject.value}_invalidated",
                    ),
                )
            )
        rows.append(
            transition(
                _FAMILY,
                state,
                EventKind.INTERNAL_DECISION,
                _LOCATION,
                TransitionRole.CONTINUATION,
                _BUNDLE,
                updates=(
                    SetEpochFromEvent("review_epoch"),
                    SetEpochFromEvent("submitted_epoch"),
                ),
            )
        )
    return tuple(rows)


def _close_rules() -> tuple:
    return (
        transition(
            _FAMILY,
            Situation.SUP_PROGRESSION,
            EventKind.CLOSURE_CONFIRMED,
            Situation.RESOLVED,
            TransitionRole.CLOSE,
            guard=ClosureReady(_CLOSURE),
        ),
    )


def _follow_up_rules() -> tuple:
    """Chase the supplier after a stretch of silence.

    The silence timer is the only thing that fires this edge, and it fires only from the
    state that already means "waiting on the supplier" -- so that situation is the guard.
    Nothing is received and nothing moves: the loop returns to where it started.
    """

    return (
        transition(
            _FAMILY,
            Situation.SUP_FOLLOWUP_DUE,
            EventKind.FOLLOW_UP_DUE,
            _LOCATION,
            TransitionRole.CONTINUATION,
            SuppressWhilePaused(FollowUpAction(_SUBJECTS)),
        ),
    )


def _control_rules() -> tuple:
    rows = []
    for state in STATES:
        if state.terminal:
            continue
        rows.extend(
            (
                transition(
                    _FAMILY,
                    state.situation,
                    EventKind.PAUSE_REQUESTED,
                    _LOCATION,
                    TransitionRole.CONTINUATION,
                    updates=(SetValue("paused", True),),
                ),
                transition(
                    _FAMILY,
                    state.situation,
                    EventKind.RESUME_REQUESTED,
                    _LOCATION,
                    TransitionRole.CONTINUATION,
                    updates=(SetValue("paused", False),),
                ),
            )
        )
    return tuple(rows)


MACHINE = FamilyMachineSpec(
    FamilySpec(_FAMILY, Lane.SUPPLIER),
    STATES,
    (
        RegisterSpec("case_epoch", tuple(range(256))),
        RegisterSpec("identity_artifact", tuple(range(21))),
        RegisterSpec("bank_artifact", tuple(range(21))),
        RegisterSpec("review_epoch", tuple(range(21))),
        RegisterSpec("submitted_epoch", tuple(range(21))),
        RegisterSpec("paused", (False, True)),
    ),
    (
        transition(
            _FAMILY,
            None,
            EventKind.WORKSTREAM_OPENED,
            Situation.SUP_FOLLOWUP_DUE,
            TransitionRole.BIRTH,
            _BUNDLE,
        ),
    )
    + _continuations()
    + _follow_up_rules()
    + _control_rules()
    + _close_rules(),
    _CLOSURE,
    SupplierRegisters,
    SupplierRegisters(
        identity_artifact=VersionState(),
        bank_artifact=VersionState(),
    ),
    (
        "paused",
        "case_epoch",
        "identity_artifact",
        "bank_artifact",
        "review_epoch",
        "submitted_epoch",
    ),
)


def _revision_event(
    registers: SupplierRegisters,
    subjects: tuple[FactSubject, ...],
    rng: Random,
) -> MachineEvent:
    candidates = tuple(
        subject
        for subject in subjects
        if getattr(registers, subject.value).required < 20
    )
    if not candidates:
        if registers.review_epoch >= 20:
            return MachineEvent(
                EventKind.PAUSE_REQUESTED,
                epoch=registers.review_epoch,
                source=DomainEventSource.USER,
            )
        return MachineEvent(
            EventKind.INTERNAL_DECISION,
            epoch=registers.review_epoch + 1,
            source=DomainEventSource.EMAIL,
        )
    subject = rng.choice(candidates or subjects)
    state = getattr(registers, subject.value)
    return MachineEvent(
        EventKind.REQUIREMENT_REVISED,
        subject,
        min(20, max(state.required, state.received) + 1),
        min(20, registers.review_epoch + 1),
        DomainEventSource.USER,
    )


def _receive_event(
    registers: SupplierRegisters,
    subjects: tuple[FactSubject, ...],
    rng: Random,
) -> MachineEvent:
    missing = tuple(
        subject
        for subject in subjects
        if not getattr(registers, subject.value).current_received
    )
    if not missing:
        if registers.review_epoch < 20:
            return _revision_event(registers, subjects, rng)
        approved = _approve_event(registers, subjects, rng)
        if approved is not None:
            return approved
        return MachineEvent(
            EventKind.PAUSE_REQUESTED,
            epoch=registers.review_epoch,
            source=DomainEventSource.USER,
        )
    # A requirement occasionally moves again while the supplier is still preparing the
    # previous one -- a form gets a new edition, a certificate a new template. That is
    # what lets the requirement run more than one revision ahead of what has arrived.
    if registers.review_epoch < 20 and rng.randrange(8) == 0:
        return _revision_event(registers, subjects, rng)
    subject = rng.choice(missing)
    state = getattr(registers, subject.value)
    revision = state.required
    if revision in state.invalidated:
        revision = min(20, max(state.required, state.received) + 1)
    elif state.required - state.received >= 2 and rng.randrange(2) == 0:
        # The supplier sends the edition it had on file, which is no longer the one
        # being asked for. It advances the record but does not satisfy the requirement.
        revision = state.received + 1
    source = (
        DomainEventSource.USER if rng.randrange(8) == 0 else DomainEventSource.EMAIL
    )
    return MachineEvent(
        EventKind.FACT_RECEIVED,
        subject,
        revision,
        registers.review_epoch,
        source,
    )


def _approve_event(
    registers: SupplierRegisters,
    subjects: tuple[FactSubject, ...],
    rng: Random,
) -> MachineEvent | None:
    candidates = tuple(
        subject
        for subject in subjects
        if (
            getattr(registers, subject.value).current_received
            and not getattr(registers, subject.value).current_approved
        )
    )
    if not candidates:
        return None
    subject = rng.choice(candidates)
    state = getattr(registers, subject.value)
    return MachineEvent(
        EventKind.FACT_APPROVED,
        subject,
        max(state.required, state.received),
        registers.review_epoch,
        DomainEventSource.EMAIL,
    )


def next_normal_event(
    registers: SupplierRegisters, cursor: int, rng: Random
) -> MachineEvent:
    """Generate one legal supplier event from the current typed business state.

    ``cursor`` is retained only as a stable call-site input for the geometric tape.  It never
    selects a motif.  State drives the progression: acquire, approve, submit, revise, replace,
    and resubmit.  The shared EFSM remains the only Action authority.
    """
    del cursor
    subjects = _SUBJECTS
    if registers.paused:
        return MachineEvent(
            EventKind.RESUME_REQUESTED,
            epoch=registers.review_epoch,
            source=DomainEventSource.USER,
        )
    missing = tuple(
        subject
        for subject in subjects
        if not getattr(registers, subject.value).current_received
    )
    if missing:
        if rng.randrange(12) == 0:
            # A hold most often lands while a case is still waiting on the supplier,
            # not at the moment everything has just been approved.
            return MachineEvent(
                EventKind.PAUSE_REQUESTED,
                epoch=registers.review_epoch,
                source=DomainEventSource.USER,
            )
        return _receive_event(registers, missing, rng)

    pending_approval = _approve_event(registers, subjects, rng)
    if pending_approval is not None:
        return pending_approval

    if registers.submitted_epoch == registers.review_epoch and rng.randrange(4) == 0:
        return MachineEvent(
            EventKind.PAUSE_REQUESTED,
            epoch=registers.review_epoch,
            source=DomainEventSource.USER,
        )
    if registers.submitted_epoch < registers.review_epoch:
        return MachineEvent(
            EventKind.INTERNAL_DECISION,
            epoch=registers.review_epoch,
            source=DomainEventSource.EMAIL,
        )
    if registers.review_epoch < 20:
        return _revision_event(registers, subjects, rng)
    return MachineEvent(
        EventKind.PAUSE_REQUESTED,
        epoch=registers.review_epoch,
        source=DomainEventSource.USER,
    )
