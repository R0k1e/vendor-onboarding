"""Closed declarative next-location expressions for versioned family EFSMs."""

from __future__ import annotations

from dataclasses import dataclass

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    FactSubject,
    Situation,
)


@dataclass(frozen=True)
class StaticLocation:
    situation: Situation

    def evaluate(self, registers: object) -> Situation:
        del registers
        return self.situation

    def register_reads(self) -> frozenset[str]:
        return frozenset()

    def possible_locations(self) -> frozenset[Situation]:
        return frozenset({self.situation})


@dataclass(frozen=True)
class VersionedBundleLocation:
    subjects: tuple[FactSubject, ...]
    missing: Situation
    review: Situation
    ready: Situation
    blocking_flags: tuple[str, ...] = ()
    blocked: Situation | None = None
    consistency_checks: tuple[tuple[FactSubject, str, FactSubject], ...] = ()
    inconsistent: Situation | None = None
    submitted_epoch_register: str | None = None
    epoch_register: str | None = None

    def evaluate(self, registers: object) -> Situation:
        states = tuple(getattr(registers, subject.value) for subject in self.subjects)
        if any(not state.current_received for state in states):
            return self.missing
        if self.blocked is not None and any(
            bool(getattr(registers, flag)) for flag in self.blocking_flags
        ):
            return self.blocked
        if self.inconsistent is not None and any(
            getattr(registers, subject.value).current_approved
            and int(getattr(registers, verified))
            < getattr(registers, dependency.value).required
            for subject, verified, dependency in self.consistency_checks
        ):
            return self.inconsistent
        if any(not state.current_approved for state in states):
            return self.review
        if (
            self.submitted_epoch_register
            and self.epoch_register
            and int(getattr(registers, self.submitted_epoch_register))
            < int(getattr(registers, self.epoch_register))
        ):
            return self.review
        return self.ready

    def register_reads(self) -> frozenset[str]:
        reads = set(self.blocking_flags)
        for subject in self.subjects:
            reads.update(
                {
                    f"{subject.value}.required",
                    f"{subject.value}.received",
                    f"{subject.value}.approved",
                    f"{subject.value}.invalidated",
                }
            )
        for subject, verified, dependency in self.consistency_checks:
            reads.add(f"{subject.value}.approved")
            reads.add(f"{subject.value}.required")
            reads.add(f"{subject.value}.invalidated")
            reads.add(verified)
            reads.add(f"{dependency.value}.required")
        if self.submitted_epoch_register:
            reads.add(self.submitted_epoch_register)
        if self.epoch_register:
            reads.add(self.epoch_register)
        return frozenset(reads)

    def possible_locations(self) -> frozenset[Situation]:
        return frozenset(
            location
            for location in (
                self.missing,
                self.review,
                self.ready,
                self.blocked,
                self.inconsistent,
            )
            if location is not None
        )


def render_location_expr(expression: object) -> str:
    if isinstance(expression, StaticLocation):
        return expression.situation.value
    if isinstance(expression, VersionedBundleLocation):
        subjects = ",".join(subject.value for subject in expression.subjects)
        flags = ",".join(expression.blocking_flags) or "none"
        checks = (
            ",".join(
                f"{subject.value}:{verified}:{dependency.value}"
                for subject, verified, dependency in expression.consistency_checks
            )
            or "none"
        )
        epoch_check = (
            f"{expression.submitted_epoch_register}:{expression.epoch_register}"
            if expression.submitted_epoch_register and expression.epoch_register
            else "none"
        )
        return (
            f"versioned_location(subjects={subjects}; missing={expression.missing.value}; "
            f"review={expression.review.value}; ready={expression.ready.value}; "
            f"blocking={flags}:{expression.blocked.value if expression.blocked else 'none'}; "
            f"consistency={checks}:"
            f"{expression.inconsistent.value if expression.inconsistent else 'none'}; "
            f"submitted_epoch={epoch_check})"
        )
    raise TypeError(f"unknown location expression {type(expression).__name__}")
