"""Closed declarative action-expression vocabulary for versioned family EFSMs."""

from __future__ import annotations

from dataclasses import dataclass, replace

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    ActionRequirement,
    Channel,
    EventKind,
    FactSubject,
    MachineConfiguration,
    MachineEvent,
    RecipientClass,
)


@dataclass(frozen=True)
class StaticAction:
    requirement: ActionRequirement

    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement:
        del prior, event, next_configuration
        return self.requirement

    def register_reads(self) -> frozenset[str]:
        return frozenset()

    def event_reads(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class ActionFromEvent:
    channel: Channel
    recipient: RecipientClass
    operation: ActionOperation
    include_revision: bool = True
    epoch_register: str | None = None
    request_missing_if_never_received: bool = False

    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement:
        epoch = (
            getattr(next_configuration.registers, self.epoch_register)
            if self.epoch_register
            else event.epoch
        )
        operation = self.operation
        if (
            self.request_missing_if_never_received
            and event.subject is not None
            and getattr(prior.registers, event.subject.value).received == 0
        ):
            operation = ActionOperation.REQUEST_MISSING
        return ActionRequirement(
            self.channel,
            self.recipient,
            event.subject,
            operation,
            event.revision if self.include_revision else None,
            epoch,
        )

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.epoch_register}) if self.epoch_register else frozenset()

    def event_reads(self) -> frozenset[str]:
        reads = {"subject", "epoch"}
        if self.include_revision:
            reads.add("revision")
        return frozenset(reads)


@dataclass(frozen=True)
class StaleEpochOrEventAction:
    stale_epoch_register: str
    current_epoch_register: str
    stale_recipient: RecipientClass
    fallback_recipient: RecipientClass = RecipientClass.SUPPLIER_EXTERNAL

    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement:
        registers = next_configuration.registers
        stale_epoch = int(getattr(registers, self.stale_epoch_register))
        current_epoch = int(getattr(registers, self.current_epoch_register))
        if stale_epoch > 0 and stale_epoch < current_epoch:
            return ActionRequirement(
                Channel.INTERNAL_MESSAGE,
                self.stale_recipient,
                event.subject,
                ActionOperation.NOTIFY_STALE,
                event.revision,
                stale_epoch,
            )
        prior_state = (
            getattr(prior.registers, event.subject.value)
            if event.subject is not None
            else None
        )
        operation = (
            ActionOperation.REQUEST_MISSING
            if prior_state is not None and prior_state.received == 0
            else ActionOperation.REQUEST_REPLACEMENT
        )
        return ActionRequirement(
            Channel.EXTERNAL_EMAIL,
            self.fallback_recipient,
            event.subject,
            operation,
            event.revision,
            current_epoch,
        )

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.stale_epoch_register, self.current_epoch_register})

    def event_reads(self) -> frozenset[str]:
        return frozenset({"subject", "revision"})


@dataclass(frozen=True)
class VersionedBundleAction:
    subjects: tuple[FactSubject, ...]
    internal_recipient: RecipientClass
    epoch_register: str
    blocking_flags: tuple[str, ...] = ()
    blocking_epoch_register: str | None = None
    consistency_checks: tuple[tuple[FactSubject, str, FactSubject], ...] = ()
    submitted_epoch_register: str | None = None

    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement:
        del prior
        registers = next_configuration.registers
        epoch = int(getattr(registers, self.epoch_register))
        if self.submitted_epoch_register:
            epoch = max(epoch, int(getattr(registers, self.submitted_epoch_register)))
        if event.kind is EventKind.FACT_INVALIDATED and event.subject is not None:
            state = getattr(registers, event.subject.value)
            return ActionRequirement(
                Channel.EXTERNAL_EMAIL,
                RecipientClass.SUPPLIER_EXTERNAL,
                event.subject,
                ActionOperation.REQUEST_REPLACEMENT,
                state.required,
                epoch,
            )
        for subject in self.subjects:
            state = getattr(registers, subject.value)
            if not state.current_received:
                operation = (
                    ActionOperation.REQUEST_MISSING
                    if state.received == 0
                    else ActionOperation.REQUEST_REPLACEMENT
                )
                return ActionRequirement(
                    Channel.EXTERNAL_EMAIL,
                    RecipientClass.SUPPLIER_EXTERNAL,
                    subject,
                    operation,
                    state.required,
                    epoch,
                )
        for index, flag in enumerate(self.blocking_flags):
            if bool(getattr(registers, flag)):
                subject = self.subjects[min(index, len(self.subjects) - 1)]
                blocking_epoch = (
                    int(getattr(registers, self.blocking_epoch_register))
                    if self.blocking_epoch_register
                    else 0
                )
                if blocking_epoch >= epoch and blocking_epoch > 0:
                    return ActionRequirement(
                        Channel.INTERNAL_MESSAGE,
                        self.internal_recipient,
                        subject,
                        ActionOperation.ADVANCE,
                        None,
                        blocking_epoch,
                    )
                return ActionRequirement(
                    Channel.INTERNAL_MESSAGE,
                    self.internal_recipient,
                    subject,
                    ActionOperation.ESCALATE_MISMATCH,
                    None,
                    blocking_epoch if blocking_epoch else epoch,
                )
        for subject, verified_register, dependency_subject in self.consistency_checks:
            check = getattr(registers, subject.value)
            if not check.current_approved:
                continue
            dependency = getattr(registers, dependency_subject.value)
            if int(getattr(registers, verified_register)) < dependency.required:
                if dependency.current_approved:
                    return ActionRequirement(
                        Channel.INTERNAL_MESSAGE,
                        self.internal_recipient,
                        subject,
                        ActionOperation.ESCALATE_MISMATCH,
                        dependency.required,
                        epoch,
                    )
                return ActionRequirement(
                    Channel.EXTERNAL_EMAIL,
                    RecipientClass.SUPPLIER_EXTERNAL,
                    subject,
                    ActionOperation.REQUEST_REPLACEMENT,
                    dependency.required,
                    epoch,
                )
        if (
            event.kind is EventKind.FACT_RECEIVED
            and event.subject is not None
            and all(
                getattr(registers, subject.value).current_received
                for subject in self.subjects
            )
        ):
            return ActionRequirement(
                Channel.INTERNAL_MESSAGE,
                self.internal_recipient,
                event.subject,
                ActionOperation.SUBMIT_REVIEW,
                event.revision,
                epoch,
            )
        for subject in self.subjects:
            state = getattr(registers, subject.value)
            if not state.current_approved:
                return ActionRequirement(
                    Channel.INTERNAL_MESSAGE,
                    self.internal_recipient,
                    subject,
                    ActionOperation.SUBMIT_REVIEW,
                    state.received,
                    epoch,
                )
        if self.submitted_epoch_register and int(
            getattr(registers, self.submitted_epoch_register)
        ) < int(getattr(registers, self.epoch_register)):
            return ActionRequirement(
                Channel.INTERNAL_MESSAGE,
                self.internal_recipient,
                None,
                ActionOperation.SUBMIT_REVIEW,
                None,
                int(getattr(registers, self.epoch_register)),
            )
        return ActionRequirement(
            Channel.INTERNAL_MESSAGE,
            self.internal_recipient,
            None,
            ActionOperation.ADVANCE,
            None,
            epoch,
        )

    def register_reads(self) -> frozenset[str]:
        reads = {self.epoch_register}
        reads.update(self.blocking_flags)
        if self.blocking_epoch_register:
            reads.add(self.blocking_epoch_register)
        if self.submitted_epoch_register:
            reads.add(self.submitted_epoch_register)
        for _subject, verified_register, dependency_subject in self.consistency_checks:
            reads.add(verified_register)
            reads.add(f"{dependency_subject.value}.required")
        for subject in self.subjects:
            reads.update(
                {
                    f"{subject.value}.required",
                    f"{subject.value}.received",
                    f"{subject.value}.approved",
                    f"{subject.value}.invalidated",
                }
            )
        return frozenset(reads)

    def event_reads(self) -> frozenset[str]:
        return frozenset({"kind", "subject", "revision"})


@dataclass(frozen=True)
class FollowUpAction:
    """Chase the supplier for the first artifact it still owes.

    This fires on a silence timer rather than on an inbound event, so it reads no event
    fields at all -- only which subject is still outstanding and which revision of it is
    required.  It never advances business state: chasing is asking again, not receiving.
    """

    subjects: tuple[FactSubject, ...]

    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement | None:
        del prior, event
        registers = next_configuration.registers
        for subject in self.subjects:
            state = getattr(registers, subject.value)
            if not state.current_received:
                return ActionRequirement(
                    Channel.EXTERNAL_EMAIL,
                    RecipientClass.SUPPLIER_EXTERNAL,
                    subject,
                    ActionOperation.FOLLOW_UP,
                    state.required,
                    None,
                )
        return None

    def register_reads(self) -> frozenset[str]:
        reads: set[str] = set()
        for subject in self.subjects:
            reads.update(
                {
                    f"{subject.value}.required",
                    f"{subject.value}.received",
                    f"{subject.value}.approved",
                    f"{subject.value}.invalidated",
                }
            )
        return frozenset(reads)

    def event_reads(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class SuppressWhilePaused:
    """Keep pause semantics inside the same EFSM Action expression authority."""

    inner: object

    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement | None:
        if bool(getattr(next_configuration.registers, "paused")):
            return None
        return self.inner.evaluate(prior, event, next_configuration)

    def register_reads(self) -> frozenset[str]:
        return frozenset({"paused"}) | self.inner.register_reads()

    def event_reads(self) -> frozenset[str]:
        return self.inner.event_reads()


@dataclass(frozen=True)
class BindCaseEpoch:
    """Bind every concrete Action to the cumulative case epoch."""

    inner: object
    register: str = "case_epoch"

    def evaluate(
        self,
        prior: MachineConfiguration,
        event: MachineEvent,
        next_configuration: MachineConfiguration,
    ) -> ActionRequirement | None:
        requirement = self.inner.evaluate(prior, event, next_configuration)
        if requirement is None:
            return None
        return replace(
            requirement,
            epoch=int(getattr(next_configuration.registers, self.register)),
        )

    def register_reads(self) -> frozenset[str]:
        return frozenset({self.register}) | self.inner.register_reads()

    def event_reads(self) -> frozenset[str]:
        return self.inner.event_reads()


def render_action_expr(expression: object) -> str:
    if isinstance(expression, StaticAction):
        item = expression.requirement
        return "/".join(
            (
                item.channel.value,
                item.recipient.value,
                item.subject.value if item.subject else "none",
                item.operation.value,
                str(item.revision) if item.revision is not None else "none",
                str(item.epoch) if item.epoch is not None else "none",
            )
        )
    if isinstance(expression, ActionFromEvent):
        return (
            f"from_event({expression.channel.value}/"
            f"{expression.recipient.value}/{expression.operation.value})"
        )
    if isinstance(expression, StaleEpochOrEventAction):
        return (
            "stale_epoch_or_event("
            f"stale={expression.stale_epoch_register}; "
            f"current={expression.current_epoch_register}; "
            f"recipient={expression.stale_recipient.value}; "
            f"fallback={expression.fallback_recipient.value})"
        )
    if isinstance(expression, VersionedBundleAction):
        subjects = ",".join(subject.value for subject in expression.subjects)
        flags = ",".join(expression.blocking_flags) or "none"
        consistency = (
            ",".join(
                f"{subject.value}:{verified}:{dependency.value}"
                for subject, verified, dependency in expression.consistency_checks
            )
            or "none"
        )
        submitted = expression.submitted_epoch_register or "none"
        blocking_epoch = expression.blocking_epoch_register or "none"
        return (
            f"versioned_bundle(subjects={subjects}; epoch={expression.epoch_register}; "
            f"submitted_epoch={submitted}; blocking={flags}; "
            f"blocking_epoch={blocking_epoch}; consistency={consistency})"
        )
    if isinstance(expression, FollowUpAction):
        subjects = ",".join(subject.value for subject in expression.subjects)
        return f"follow_up(subjects={subjects})"
    if isinstance(expression, SuppressWhilePaused):
        return f"suppress_while_paused({render_action_expr(expression.inner)})"
    if isinstance(expression, BindCaseEpoch):
        return (
            f"bind_case_epoch({expression.register}; "
            f"{render_action_expr(expression.inner)})"
        )
    raise TypeError(f"unknown action expression {type(expression).__name__}")
