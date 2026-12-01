"""Closed declarative closure vocabulary shared by every family EFSM."""

from __future__ import annotations

from dataclasses import dataclass

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    DomainEventSource,
    EventKind,
    FactSubject,
    MachineEvent,
)


@dataclass(frozen=True)
class VersionedClosure:
    subjects: tuple[FactSubject, ...]
    review_epoch_register: str
    settled_epoch_register: str
    consistency_checks: tuple[tuple[FactSubject, str, FactSubject], ...] = ()
    blocking_flags: tuple[tuple[FactSubject, str], ...] = ()
    paused_register: str = "paused"

    def rank(self, registers: object) -> tuple[int, ...]:
        versions = tuple(getattr(registers, subject.value) for subject in self.subjects)
        return (
            int(bool(getattr(registers, self.paused_register))),
            sum(not state.current_received for state in versions),
            sum(not state.current_approved for state in versions),
            sum(
                getattr(registers, subject.value).current_approved
                and int(getattr(registers, scalar))
                != int(getattr(getattr(registers, dependency.value), "required"))
                for subject, scalar, dependency in self.consistency_checks
            ),
            sum(
                bool(getattr(registers, flag)) for _subject, flag in self.blocking_flags
            ),
            int(
                int(getattr(registers, self.settled_epoch_register))
                != int(getattr(registers, self.review_epoch_register))
            ),
        )

    def ready(self, registers: object) -> bool:
        return self.rank(registers) == (0, 0, 0, 0, 0, 0)

    def repair_candidates(self, registers: object) -> tuple[MachineEvent, ...]:
        epoch = int(getattr(registers, self.review_epoch_register))
        if bool(getattr(registers, self.paused_register)):
            return (
                MachineEvent(
                    EventKind.RESUME_REQUESTED,
                    epoch=epoch,
                    source=DomainEventSource.USER,
                ),
            )
        for subject in self.subjects:
            state = getattr(registers, subject.value)
            if not state.current_received:
                # A revision that was invalidated cannot arrive again; its
                # replacement is the next one after everything on file.
                revision = state.required
                if revision in state.invalidated or (
                    state.received >= revision and state.received in state.invalidated
                ):
                    revision = min(20, max(state.required, state.received) + 1)
                return (
                    MachineEvent(
                        EventKind.FACT_RECEIVED,
                        subject,
                        revision,
                        epoch,
                        # Evidence comes from the supplier, so it arrives the way the
                        # supplier sends it -- as mail -- in the closure tail too.
                        DomainEventSource.EMAIL,
                    ),
                )
        for subject in self.subjects:
            state = getattr(registers, subject.value)
            if not state.current_approved:
                # The revision to approve is the latest one on file, which is
                # newer than the required one when the supplier sent an update
                # nobody asked for.
                return (
                    MachineEvent(
                        EventKind.FACT_APPROVED,
                        subject,
                        max(state.required, state.received),
                        epoch,
                    ),
                )
        for subject, scalar, dependency in self.consistency_checks:
            state = getattr(registers, dependency.value)
            if int(getattr(registers, scalar)) != int(state.required):
                return (
                    MachineEvent(
                        EventKind.FACT_APPROVED, subject, state.required, epoch
                    ),
                )
        for subject, flag in self.blocking_flags:
            if bool(getattr(registers, flag)):
                state = getattr(registers, subject.value)
                return (
                    MachineEvent(
                        EventKind.FACT_APPROVED, subject, state.required, epoch
                    ),
                )
        if int(getattr(registers, self.settled_epoch_register)) != epoch:
            return (MachineEvent(EventKind.INTERNAL_DECISION, epoch=epoch),)
        return ()

    def register_reads(self) -> frozenset[str]:
        reads = {
            self.paused_register,
            self.review_epoch_register,
            self.settled_epoch_register,
        }
        for subject in self.subjects:
            reads.update(
                {
                    f"{subject.value}.required",
                    f"{subject.value}.received",
                    f"{subject.value}.approved",
                    f"{subject.value}.invalidated",
                }
            )
        reads.update(scalar for _subject, scalar, _path in self.consistency_checks)
        reads.update(
            subject.value for _subject, _scalar, subject in self.consistency_checks
        )
        reads.update(flag for _subject, flag in self.blocking_flags)
        return frozenset(reads)
