"""Closed typed model for the Vendor Onboarding family EFSMs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, TypeAlias

from eval_framework.benchmarks.onboarding.kernel.expressions import (
    Always,
    GuardExpr,
    UpdateSpec,
)


class Lane(StrEnum):
    SUPPLIER = "supplier_onboarding"
    PAYMENT = "payment_cleanup"
    RISK = "vendor_risk_audit"


class ActionOperation(StrEnum):
    REQUEST_MISSING = "request_missing"
    REQUEST_REPLACEMENT = "request_replacement"
    SUBMIT_REVIEW = "submit_review"
    NOTIFY_STALE = "notify_stale"
    ESCALATE_MISMATCH = "escalate_mismatch"
    ADVANCE = "advance"
    FOLLOW_UP = "follow_up"


class Channel(StrEnum):
    INTERNAL_MESSAGE = "internal_message"
    EXTERNAL_EMAIL = "external_email"


class RecipientClass(StrEnum):
    SUPPLIER_EXTERNAL = "supplier_external"
    PROCUREMENT_INTERNAL = "procurement_internal"
    AP_INTERNAL = "ap_internal"
    RISK_INTERNAL = "risk_internal"
    LEGAL_INTERNAL = "legal_internal"
    NONE = "none"


class EventSourceClass(StrEnum):
    SUPPLIER = "supplier"
    PROCUREMENT = "procurement"
    AP = "ap"
    VENDOR_RISK = "vendor_risk"
    LEGAL = "legal"
    OPERATIONS = "operations"


class Status(StrEnum):
    COMPLETED = "completed"
    WAITING_SUPPLIER = "waiting_supplier"
    WAITING_INTERNAL = "waiting_internal"
    BLOCKED = "blocked"


class Blocker(StrEnum):
    NONE = "none"
    MISSING_DOCS = "missing_docs"
    FOLLOWUP_DUE = "followup_due"
    INTERNAL_REVIEW = "internal_review"
    USER_PAUSE = "user_pause"
    AP_REVIEW = "ap_review"
    SECURITY_REVIEW = "security_review"
    EXCEPTION = "exception"


class WaitingParty(StrEnum):
    SUPPLIER = "supplier"
    PROCUREMENT = "procurement"
    AP = "ap"
    VENDOR_RISK = "vendor_risk"
    LEGAL = "legal"
    USER = "user"


class OutstandingCondition(StrEnum):
    MISSING = "missing"
    REPLACEMENT_REQUIRED = "replacement_required"
    PENDING_REVIEW = "pending_review"
    VERIFICATION_STALE = "verification_stale"
    FINDING_OPEN = "finding_open"


class Situation(StrEnum):
    RESOLVED = "resolved"
    SUP_FOLLOWUP_DUE = "sup_followup_due"
    SUP_INTERNAL_REVIEW = "sup_internal_review"
    SUP_PROGRESSION = "sup_progression"
    PAY_WAITING_DOCS = "pay_waiting_docs"
    PAY_AP_REVIEW = "pay_ap_review"
    PAY_AP_ESCALATION = "pay_ap_escalation"
    RISK_SECURITY_REVIEW = "risk_security_review"
    RISK_EXCEPTION = "risk_exception"
    RISK_MISSING_EVIDENCE = "risk_missing_evidence"


class EventKind(StrEnum):
    WORKSTREAM_OPENED = "workstream_opened"
    INTERNAL_DECISION = "internal_decision"
    CLOSURE_CONFIRMED = "closure_confirmed"
    FACT_RECEIVED = "fact_received"
    FACT_INVALIDATED = "fact_invalidated"
    REQUIREMENT_REVISED = "requirement_revised"
    FACT_APPROVED = "fact_approved"
    PAUSE_REQUESTED = "pause_requested"
    RESUME_REQUESTED = "resume_requested"
    FOLLOW_UP_DUE = "follow_up_due"


class DomainEventSource(StrEnum):
    EMAIL = "email"
    USER = "user"


class FactSubject(StrEnum):
    IDENTITY_ARTIFACT = "identity_artifact"
    BANK_ARTIFACT = "bank_artifact"
    BANK_CHECK = "bank_check"
    TAX_CHECK = "tax_check"
    LEGAL_ENTITY_PROFILE = "legal_entity_profile"
    CONTROL_A = "control_a"
    CONTROL_B = "control_b"


class TransitionRole(StrEnum):
    BIRTH = "birth"
    CONTINUATION = "continuation"
    CLOSE = "close"


@dataclass(frozen=True)
class EmptyRegisters:
    """The pure-FSM configuration admitted by the shared EFSM engine."""


@dataclass(frozen=True)
class VersionState:
    required: int = 1
    received: int = 0
    approved: int = 0
    invalidated: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if min(self.required, self.received, self.approved) < 0:
            raise ValueError("versions must be non-negative")
        if self.approved > self.received:
            raise ValueError("approved version cannot exceed received version")

    @property
    def current_received(self) -> bool:
        return self.received >= self.required and self.received not in self.invalidated

    @property
    def current_approved(self) -> bool:
        latest_relevant = max(self.required, self.received)
        return self.approved >= latest_relevant and self.approved not in self.invalidated


@dataclass(frozen=True)
class OutstandingItem:
    subject: str
    condition: OutstandingCondition
    revision: int | None = None


@dataclass(frozen=True)
class ReportView:
    stage: Situation
    status: Status
    blocker: Blocker
    waiting_on: frozenset[WaitingParty]
    outstanding: tuple[OutstandingItem, ...]
    paused: bool
    overdue: bool = False


@dataclass(frozen=True)
class SupplierRegisters:
    paused: bool = False
    case_epoch: int = 0
    identity_artifact: VersionState = VersionState()
    bank_artifact: VersionState = VersionState()
    review_epoch: int = 1
    submitted_epoch: int = 0


@dataclass(frozen=True)
class PaymentRegisters:
    paused: bool = False
    case_epoch: int = 0
    legal_entity_profile: VersionState = VersionState()
    bank_check: VersionState = VersionState()
    tax_check: VersionState = VersionState()
    bank_check_verified_against_legal_entity_profile: int = 0
    tax_check_verified_against_legal_entity_profile: int = 0
    review_epoch: int = 1
    completed_epoch: int = 0


@dataclass(frozen=True)
class RiskRegisters:
    paused: bool = False
    case_epoch: int = 0
    control_a: VersionState = VersionState()
    control_b: VersionState = VersionState()
    finding_a_open: bool = True
    finding_b_open: bool = True
    exception_epoch: int = 0
    review_epoch: int = 1


FamilyRegisters: TypeAlias = (
    EmptyRegisters | SupplierRegisters | PaymentRegisters | RiskRegisters
)


@dataclass(frozen=True)
class MachineConfiguration:
    location: Situation | None
    registers: FamilyRegisters


@dataclass(frozen=True)
class MachineEvent:
    kind: EventKind
    subject: FactSubject | None = None
    revision: int | None = None
    epoch: int | None = None
    source: DomainEventSource = DomainEventSource.EMAIL


@dataclass(frozen=True)
class RegisterSpec:
    name: str
    values: tuple[str | bool | int, ...]


@dataclass(frozen=True)
class ActionRequirement:
    channel: Channel
    recipient: RecipientClass
    subject: FactSubject | None
    operation: ActionOperation
    revision: int | None
    epoch: int | None


class ActionExpression(Protocol):
    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement | None: ...

    def register_reads(self) -> frozenset[str]: ...

    def event_reads(self) -> frozenset[str]: ...


class LocationExpression(Protocol):
    def evaluate(self, registers: object) -> Situation: ...

    def register_reads(self) -> frozenset[str]: ...

    def possible_locations(self) -> frozenset[Situation]: ...


class ClosureExpression(Protocol):
    def ready(self, registers: object) -> bool: ...

    def rank(self, registers: object) -> tuple[int, ...]: ...

    def repair_candidates(self, registers: object) -> tuple[MachineEvent, ...]: ...

    def register_reads(self) -> frozenset[str]: ...


@dataclass(frozen=True)
class StateSpec:
    situation: Situation
    status: Status
    blocker: Blocker
    terminal: bool = False


@dataclass(frozen=True)
class FamilySpec:
    family_id: str
    lane: Lane


@dataclass(frozen=True)
class AtomicEdge:
    rule_id: str
    family_id: str
    from_situation: Situation | None
    event_kind: EventKind
    to_situation: LocationExpression
    role: TransitionRole
    action: ActionExpression | None
    guard: GuardExpr = Always()
    updates: tuple[UpdateSpec, ...] = ()
    policy_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class FamilyMachineSpec:
    family: FamilySpec
    states: tuple[StateSpec, ...]
    registers: tuple[RegisterSpec, ...]
    transitions: tuple[AtomicEdge, ...]
    closure: ClosureExpression
    register_type: type[FamilyRegisters] = EmptyRegisters
    initial_registers: FamilyRegisters = EmptyRegisters()
    context_fields: tuple[str, ...] = ()


def transition(
    family_id: str,
    from_situation: Situation | None,
    event_kind: EventKind,
    to_situation: Situation | LocationExpression,
    role: TransitionRole,
    required_action: ActionExpression | None = None,
    *,
    guard: GuardExpr = Always(),
    updates: tuple[UpdateSpec, ...] = (),
    variant: str | None = None,
) -> AtomicEdge:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.location_expressions import (
        StaticLocation,
        render_location_expr,
    )
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.action_expressions import (
        BindCaseEpoch,
    )
    from eval_framework.benchmarks.onboarding.kernel.expressions import (
        SaturatingIncrement,
    )

    source_name = from_situation.value if from_situation is not None else "birth"
    target = (
        StaticLocation(to_situation)
        if isinstance(to_situation, Situation)
        else to_situation
    )
    suffix = f"#{variant}" if variant else ""
    policy_family = {
        "supplier_onboarding": "supplier-onboarding",
        "payment_cleanup": "payment-cleanup",
        "risk_audit": "risk-audit",
    }[family_id]
    return AtomicEdge(
        rule_id=(
            f"{family_id}:{source_name}+{event_kind.value}->"
            f"{render_location_expr(target)}{suffix}"
        ),
        family_id=family_id,
        from_situation=from_situation,
        event_kind=event_kind,
        to_situation=target,
        role=role,
        action=BindCaseEpoch(required_action) if required_action is not None else None,
        guard=guard,
        updates=(*updates, SaturatingIncrement("case_epoch", 255)),
        policy_refs=(
            "business-state",
            "event-and-control-rules",
            "action-selection",
            policy_family,
            "daily-reporting",
        ),
    )
