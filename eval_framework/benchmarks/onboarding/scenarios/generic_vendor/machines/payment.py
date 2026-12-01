"""Payment-cleanup versioned EFSM with entity-consistency context and planner."""

from random import Random

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.action_expressions import (
    ActionFromEvent,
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
    SetScalarFromVersion,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.closure_expressions import (
    VersionedClosure,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Blocker,
    Channel,
    DomainEventSource,
    EventKind,
    FactSubject,
    FamilyMachineSpec,
    FamilySpec,
    Lane,
    MachineEvent,
    PaymentRegisters,
    RecipientClass,
    RegisterSpec,
    Situation,
    StateSpec,
    Status,
    TransitionRole,
    VersionState,
    transition,
)
from eval_framework.benchmarks.onboarding.kernel.expressions import SetValue
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.location_expressions import (
    VersionedBundleLocation,
)

_FAMILY = "payment_cleanup"
_SUBJECTS = (
    FactSubject.LEGAL_ENTITY_PROFILE,
    FactSubject.BANK_CHECK,
    FactSubject.TAX_CHECK,
)
_BUNDLE = SuppressWhilePaused(
    VersionedBundleAction(
        _SUBJECTS,
        RecipientClass.AP_INTERNAL,
        "review_epoch",
        consistency_checks=(
            (
                FactSubject.BANK_CHECK,
                "bank_check_verified_against_legal_entity_profile",
                FactSubject.LEGAL_ENTITY_PROFILE,
            ),
            (
                FactSubject.TAX_CHECK,
                "tax_check_verified_against_legal_entity_profile",
                FactSubject.LEGAL_ENTITY_PROFILE,
            ),
        ),
    )
)
_LOCATION = VersionedBundleLocation(
    _SUBJECTS,
    Situation.PAY_WAITING_DOCS,
    Situation.PAY_AP_REVIEW,
    Situation.PAY_AP_REVIEW,
    consistency_checks=(
        (
            FactSubject.BANK_CHECK,
            "bank_check_verified_against_legal_entity_profile",
            FactSubject.LEGAL_ENTITY_PROFILE,
        ),
        (
            FactSubject.TAX_CHECK,
            "tax_check_verified_against_legal_entity_profile",
            FactSubject.LEGAL_ENTITY_PROFILE,
        ),
    ),
    inconsistent=Situation.PAY_AP_ESCALATION,
)
_CLOSURE = VersionedClosure(
    _SUBJECTS,
    "review_epoch",
    "completed_epoch",
    consistency_checks=(
        (
            FactSubject.BANK_CHECK,
            "bank_check_verified_against_legal_entity_profile",
            FactSubject.LEGAL_ENTITY_PROFILE,
        ),
        (
            FactSubject.TAX_CHECK,
            "tax_check_verified_against_legal_entity_profile",
            FactSubject.LEGAL_ENTITY_PROFILE,
        ),
    ),
)

STATES = (
    StateSpec(
        Situation.PAY_WAITING_DOCS, Status.WAITING_SUPPLIER, Blocker.MISSING_DOCS
    ),
    StateSpec(Situation.PAY_AP_REVIEW, Status.WAITING_INTERNAL, Blocker.AP_REVIEW),
    StateSpec(Situation.PAY_AP_ESCALATION, Status.WAITING_INTERNAL, Blocker.AP_REVIEW),
    StateSpec(Situation.RESOLVED, Status.COMPLETED, Blocker.NONE, terminal=True),
)


def _continuations() -> tuple:
    rows = []
    for state in (
        Situation.PAY_WAITING_DOCS,
        Situation.PAY_AP_REVIEW,
        Situation.PAY_AP_ESCALATION,
    ):
        for subject in _SUBJECTS:
            common = dict(guard=EventSubjectEquals(subject), variant=subject.value)
            revised_updates = [SetVersionFromEvent(subject.value, "required")]
            revised_updates.append(SetEpochFromEvent("review_epoch"))
            approval_updates = [
                SetVersionFromEvent(subject.value, "received"),
                SetVersionFromEvent(subject.value, "approved"),
            ]
            if subject is FactSubject.BANK_CHECK:
                approval_updates.append(
                    SetScalarFromVersion(
                        "bank_check_verified_against_legal_entity_profile",
                        FactSubject.LEGAL_ENTITY_PROFILE.value,
                    )
                )
            elif subject is FactSubject.TAX_CHECK:
                approval_updates.append(
                    SetScalarFromVersion(
                        "tax_check_verified_against_legal_entity_profile",
                        FactSubject.LEGAL_ENTITY_PROFILE.value,
                    )
                )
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
                        updates=tuple(approval_updates),
                        **common,
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.REQUIREMENT_REVISED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        SuppressWhilePaused(
                            ActionFromEvent(
                                Channel.EXTERNAL_EMAIL,
                                RecipientClass.SUPPLIER_EXTERNAL,
                                ActionOperation.REQUEST_REPLACEMENT,
                                epoch_register="review_epoch",
                                request_missing_if_never_received=True,
                            ),
                        ),
                        updates=tuple(revised_updates),
                        **common,
                    ),
                    transition(
                        _FAMILY,
                        state,
                        EventKind.FACT_INVALIDATED,
                        _LOCATION,
                        TransitionRole.CONTINUATION,
                        _BUNDLE,
                        updates=(InvalidateEventRevision(subject.value),),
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
                    SetEpochFromEvent("completed_epoch"),
                ),
            )
        )
    return tuple(rows)


def _close_rules() -> tuple:
    return (
        transition(
            _FAMILY,
            Situation.PAY_AP_REVIEW,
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
            Situation.PAY_WAITING_DOCS,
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
    FamilySpec(_FAMILY, Lane.PAYMENT),
    STATES,
    (RegisterSpec("case_epoch", tuple(range(256))),)
    + tuple(
        RegisterSpec(name, tuple(range(21)))
        for name in (
            "legal_entity_profile",
            "bank_check",
            "tax_check",
            "bank_check_verified_against_legal_entity_profile",
            "tax_check_verified_against_legal_entity_profile",
            "review_epoch",
            "completed_epoch",
            "paused",
        )
    ),
    (
        transition(
            _FAMILY,
            None,
            EventKind.WORKSTREAM_OPENED,
            Situation.PAY_WAITING_DOCS,
            TransitionRole.BIRTH,
            _BUNDLE,
        ),
    )
    + _continuations()
    + _follow_up_rules()
    + _control_rules()
    + _close_rules(),
    _CLOSURE,
    PaymentRegisters,
    PaymentRegisters(
        legal_entity_profile=VersionState(),
        bank_check=VersionState(),
        tax_check=VersionState(),
    ),
    (
        "paused",
        "case_epoch",
        "legal_entity_profile",
        "bank_check",
        "tax_check",
        "bank_check_verified_against_legal_entity_profile",
        "tax_check_verified_against_legal_entity_profile",
        "review_epoch",
        "completed_epoch",
    ),
)


def _receive_event(
    registers: PaymentRegisters,
    rng: Random,
) -> MachineEvent:
    subjects = _SUBJECTS
    missing = tuple(
        subject
        for subject in subjects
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


def _approve_event(
    registers: PaymentRegisters,
    rng: Random,
) -> MachineEvent | None:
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


def _revise_event(registers: PaymentRegisters, rng: Random) -> MachineEvent:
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


def _invalidate_check(registers: PaymentRegisters, rng: Random) -> MachineEvent | None:
    candidates = tuple(
        subject
        for subject in (FactSubject.BANK_CHECK, FactSubject.TAX_CHECK)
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
    registers: PaymentRegisters, cursor: int, rng: Random
) -> MachineEvent:
    """Generate payment events from typed registers, not a cursor motif cycle."""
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

    if registers.completed_epoch == registers.review_epoch and rng.randrange(4) == 0:
        return MachineEvent(
            EventKind.PAUSE_REQUESTED,
            epoch=registers.review_epoch,
            source=DomainEventSource.USER,
        )
    # A legal-entity revision makes previously approved checks inconsistent. Repairing the
    # check approval afterward is a distinct state-dependent dependency edge.
    for subject, verified_name, dependency in (
        (FactSubject.BANK_CHECK, "bank_check_verified_against_legal_entity_profile", FactSubject.LEGAL_ENTITY_PROFILE),
        (FactSubject.TAX_CHECK, "tax_check_verified_against_legal_entity_profile", FactSubject.LEGAL_ENTITY_PROFILE),
    ):
        dependency_state = getattr(registers, dependency.value)
        if int(getattr(registers, verified_name)) < dependency_state.required:
            state = getattr(registers, subject.value)
            return MachineEvent(
                EventKind.FACT_APPROVED,
                subject,
                max(state.required, state.received),
                registers.review_epoch,
                DomainEventSource.EMAIL,
            )

    if registers.completed_epoch < registers.review_epoch:
        return MachineEvent(
            EventKind.INTERNAL_DECISION,
            epoch=registers.review_epoch,
            source=DomainEventSource.EMAIL,
        )
    if registers.review_epoch < 20:
        return _revise_event(registers, rng)
    invalidated = _invalidate_check(registers, rng)
    return invalidated or MachineEvent(
        EventKind.PAUSE_REQUESTED,
        epoch=registers.review_epoch,
        source=DomainEventSource.USER,
    )
