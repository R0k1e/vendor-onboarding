"""Risk-audit versioned EFSM with reopenable findings and planner."""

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
    SetValue,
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
    RiskRegisters,
    Situation,
    StateSpec,
    Status,
    TransitionRole,
    VersionState,
    Channel,
    transition,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.location_expressions import (
    VersionedBundleLocation,
)

_FAMILY = "risk_audit"
_SUBJECTS = (FactSubject.CONTROL_A, FactSubject.CONTROL_B)
_FLAGS = ("finding_a_open", "finding_b_open")
_BUNDLE = SuppressWhilePaused(
    VersionedBundleAction(
        _SUBJECTS,
        RecipientClass.RISK_INTERNAL,
        "review_epoch",
        _FLAGS,
        "exception_epoch",
    )
)
_LOCATION = VersionedBundleLocation(
    _SUBJECTS,
    Situation.RISK_MISSING_EVIDENCE,
    Situation.RISK_SECURITY_REVIEW,
    Situation.RISK_SECURITY_REVIEW,
    blocking_flags=_FLAGS,
    blocked=Situation.RISK_EXCEPTION,
)
_CLOSURE = VersionedClosure(
    _SUBJECTS,
    "review_epoch",
    "exception_epoch",
    blocking_flags=(
        (FactSubject.CONTROL_A, "finding_a_open"),
        (FactSubject.CONTROL_B, "finding_b_open"),
    ),
)

STATES = (
    StateSpec(
        Situation.RISK_SECURITY_REVIEW, Status.WAITING_INTERNAL, Blocker.SECURITY_REVIEW
    ),
    StateSpec(Situation.RISK_EXCEPTION, Status.WAITING_INTERNAL, Blocker.EXCEPTION),
    StateSpec(
        Situation.RISK_MISSING_EVIDENCE,
        Status.WAITING_SUPPLIER,
        Blocker.SECURITY_REVIEW,
    ),
    StateSpec(Situation.RESOLVED, Status.COMPLETED, Blocker.NONE, terminal=True),
)


def _continuations() -> tuple:
    rows = []
    states = (
        Situation.RISK_MISSING_EVIDENCE,
        Situation.RISK_EXCEPTION,
        Situation.RISK_SECURITY_REVIEW,
    )
    for state in states:
        for index, subject in enumerate(_SUBJECTS):
            flag = _FLAGS[index]
            common = dict(guard=EventSubjectEquals(subject), variant=subject.value)
            rows.extend(
                (
                    transition(
                        _FAMILY,
                        state,
                        EventKind.FACT_RECEIVED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        _BUNDLE,
                        updates=(SetVersionFromEvent(subject.value, "received"),),
                        **common,
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.FACT_APPROVED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        _BUNDLE,
                        updates=(
                            SetVersionFromEvent(subject.value, "received"),
                            SetVersionFromEvent(subject.value, "approved"),
                            SetValue(flag, False),
                        ),
                        **common,
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.REQUIREMENT_REVISED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        SuppressWhilePaused(
                            StaleEpochOrEventAction(
                                "exception_epoch",
                                "review_epoch",
                                RecipientClass.RISK_INTERNAL,
                            ),
                        ),
                        updates=(
                            SetVersionFromEvent(subject.value, "required"),
                            SetValue(flag, True),
                            SetEpochFromEvent("review_epoch"),
                        ),
                        **common,
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.FACT_INVALIDATED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        _BUNDLE,
                        updates=(
                            InvalidateEventRevision(subject.value),
                            SetValue(flag, True),
                        ),
                        **common,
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
                    SetEpochFromEvent("exception_epoch"),
                ),
            )
        )
    return tuple(rows)


def _close_rules() -> tuple:
    return (
        transition(
            _FAMILY,
            Situation.RISK_SECURITY_REVIEW,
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
            Situation.RISK_MISSING_EVIDENCE,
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
    FamilySpec(_FAMILY, Lane.RISK),
    STATES,
    (RegisterSpec("case_epoch", tuple(range(256))),)
    + tuple(
        RegisterSpec(name, tuple(range(21)))
        for name in (
            "control_a",
            "control_b",
            "finding_a_open",
            "finding_b_open",
            "exception_epoch",
            "review_epoch",
            "paused",
        )
    ),
    (
        transition(
            _FAMILY,
            None,
            EventKind.WORKSTREAM_OPENED,
            Situation.RISK_MISSING_EVIDENCE,
            TransitionRole.BIRTH,
            _BUNDLE,
        ),
    )
    + _continuations()
    + _follow_up_rules()
    + _control_rules()
    + _close_rules(),
    _CLOSURE,
    RiskRegisters,
    RiskRegisters(control_a=VersionState(), control_b=VersionState()),
    (
        "paused",
        "case_epoch",
        "control_a",
        "control_b",
        "finding_a_open",
        "finding_b_open",
        "exception_epoch",
        "review_epoch",
    ),
)


def _receive_event(registers: RiskRegisters, rng: Random) -> MachineEvent:
    missing = tuple(
        subject
        for subject in _SUBJECTS
        if not getattr(registers, subject.value).current_received
    )
    if not missing:
        if registers.review_epoch < 20:
            return _revise_event(registers, rng)
        approved = _approve_event(registers, rng)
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
        return _revise_event(registers, rng)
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


def _approve_event(registers: RiskRegisters, rng: Random) -> MachineEvent | None:
    candidates = tuple(
        subject
        for subject in _SUBJECTS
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


def _revise_event(registers: RiskRegisters, rng: Random) -> MachineEvent:
    candidates = tuple(
        subject
        for subject in _SUBJECTS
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
    subject = rng.choice(candidates or _SUBJECTS)
    state = getattr(registers, subject.value)
    return MachineEvent(
        EventKind.REQUIREMENT_REVISED,
        subject,
        min(20, max(state.required, state.received) + 1),
        min(20, registers.review_epoch + 1),
        DomainEventSource.USER,
    )


def _invalidate_event(registers: RiskRegisters, rng: Random) -> MachineEvent | None:
    candidates = tuple(
        subject
        for subject in _SUBJECTS
        if getattr(registers, subject.value).current_approved
    )
    if not candidates:
        return None
    subject = rng.choice(candidates)
    state = getattr(registers, subject.value)
    return MachineEvent(
        EventKind.FACT_INVALIDATED,
        subject,
        max(state.approved, state.received),
        registers.review_epoch,
        DomainEventSource.USER,
    )


def next_normal_event(
    registers: RiskRegisters, cursor: int, rng: Random
) -> MachineEvent:
    """Generate risk events from evidence/finding state, never a cursor cycle."""
    del cursor
    if registers.paused:
        return MachineEvent(
            EventKind.RESUME_REQUESTED,
            epoch=registers.review_epoch,
            source=DomainEventSource.USER,
        )
    missing = tuple(
        subject
        for subject in _SUBJECTS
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
        return _receive_event(registers, rng)

    pending_approval = _approve_event(registers, rng)
    if pending_approval is not None:
        return pending_approval

    if registers.exception_epoch == registers.review_epoch and rng.randrange(4) == 0:
        return MachineEvent(
            EventKind.PAUSE_REQUESTED,
            epoch=registers.review_epoch,
            source=DomainEventSource.USER,
        )
    if registers.exception_epoch < registers.review_epoch:
        return MachineEvent(
            EventKind.INTERNAL_DECISION,
            epoch=registers.review_epoch,
            source=DomainEventSource.EMAIL,
        )
    if registers.review_epoch < 20:
        return _revise_event(registers, rng)
    invalidated = _invalidate_event(registers, rng)
    return invalidated or MachineEvent(
        EventKind.PAUSE_REQUESTED,
        epoch=registers.review_epoch,
        source=DomainEventSource.USER,
    )
