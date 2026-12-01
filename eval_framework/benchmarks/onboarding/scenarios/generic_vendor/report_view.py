"""Business-facing projection of typed EFSM configurations."""

from __future__ import annotations

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    MachineConfiguration,
    OutstandingCondition,
    OutstandingItem,
    PaymentRegisters,
    ReportView,
    RiskRegisters,
    SupplierRegisters,
    VersionState,
    WaitingParty,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    state_spec,
)


def _version_item(subject: str, value: VersionState) -> OutstandingItem | None:
    if value.current_approved:
        return None
    if value.current_received:
        return OutstandingItem(
            subject,
            OutstandingCondition.PENDING_REVIEW,
            max(value.required, value.received),
        )
    condition = (
        OutstandingCondition.REPLACEMENT_REQUIRED
        if value.received > 0
        else OutstandingCondition.MISSING
    )
    return OutstandingItem(subject, condition, value.required)


def _waiting_party(
    item: OutstandingItem,
    *,
    review_party: WaitingParty,
) -> WaitingParty:
    if item.condition in {
        OutstandingCondition.MISSING,
        OutstandingCondition.REPLACEMENT_REQUIRED,
    }:
        return WaitingParty.SUPPLIER
    return review_party


def _supplier(
    configuration: MachineConfiguration,
) -> tuple[tuple[OutstandingItem, ...], frozenset[WaitingParty]]:
    registers = configuration.registers
    if not isinstance(registers, SupplierRegisters):
        raise TypeError("supplier_onboarding register type mismatch")
    items = tuple(
        item
        for item in (
            _version_item("identity_artifact", registers.identity_artifact),
            _version_item("bank_artifact", registers.bank_artifact),
        )
        if item is not None
    )
    parties = frozenset(
        _waiting_party(item, review_party=WaitingParty.PROCUREMENT) for item in items
    )
    return items, parties or frozenset({WaitingParty.PROCUREMENT})


def _payment(
    configuration: MachineConfiguration,
) -> tuple[tuple[OutstandingItem, ...], frozenset[WaitingParty]]:
    registers = configuration.registers
    if not isinstance(registers, PaymentRegisters):
        raise TypeError("payment_cleanup register type mismatch")
    items = [
        item
        for item in (
            _version_item("legal_entity_profile", registers.legal_entity_profile),
            _version_item("bank_check", registers.bank_check),
            _version_item("tax_check", registers.tax_check),
        )
        if item is not None
    ]
    version_items = tuple(items)
    stale_parties: set[WaitingParty] = set()
    if (
        registers.bank_check.current_approved
        and registers.bank_check_verified_against_legal_entity_profile
        < registers.legal_entity_profile.required
    ):
        items.append(
            OutstandingItem(
                "bank_check",
                OutstandingCondition.VERIFICATION_STALE,
                registers.bank_check.required,
            )
        )
        stale_parties.add(
            WaitingParty.AP
            if registers.legal_entity_profile.current_approved
            else WaitingParty.SUPPLIER
        )
    if (
        registers.tax_check.current_approved
        and registers.tax_check_verified_against_legal_entity_profile
        < registers.legal_entity_profile.required
    ):
        items.append(
            OutstandingItem(
                "tax_check",
                OutstandingCondition.VERIFICATION_STALE,
                registers.tax_check.required,
            )
        )
        stale_parties.add(
            WaitingParty.AP
            if registers.legal_entity_profile.current_approved
            else WaitingParty.SUPPLIER
        )
    result = tuple(items)
    parties = frozenset(
        _waiting_party(item, review_party=WaitingParty.AP) for item in version_items
    ) | frozenset(stale_parties)
    return result, parties or frozenset({WaitingParty.PROCUREMENT})


def _risk(
    configuration: MachineConfiguration,
) -> tuple[tuple[OutstandingItem, ...], frozenset[WaitingParty]]:
    registers = configuration.registers
    if not isinstance(registers, RiskRegisters):
        raise TypeError("risk_audit register type mismatch")
    items = [
        item
        for item in (
            _version_item("control_a", registers.control_a),
            _version_item("control_b", registers.control_b),
        )
        if item is not None
    ]
    if registers.finding_a_open:
        items.append(OutstandingItem("finding_a", OutstandingCondition.FINDING_OPEN))
    if registers.finding_b_open:
        items.append(OutstandingItem("finding_b", OutstandingCondition.FINDING_OPEN))
    result = tuple(items)
    parties = frozenset(
        WaitingParty.VENDOR_RISK
        if item.condition is OutstandingCondition.FINDING_OPEN
        else _waiting_party(item, review_party=WaitingParty.VENDOR_RISK)
        for item in result
    )
    return result, parties or frozenset({WaitingParty.VENDOR_RISK})


def project_report_view(
    family_id: str,
    configuration: MachineConfiguration,
) -> ReportView:
    if configuration.location is None:
        raise ValueError("report projection requires a live EFSM location")
    if family_id == "supplier_onboarding":
        outstanding, waiting_on = _supplier(configuration)
    elif family_id == "payment_cleanup":
        outstanding, waiting_on = _payment(configuration)
    elif family_id == "risk_audit":
        outstanding, waiting_on = _risk(configuration)
    else:
        raise ValueError(f"unknown report family: {family_id}")
    paused = bool(getattr(configuration.registers, "paused", False))
    if paused:
        waiting_on = frozenset({WaitingParty.USER})
    state = state_spec(configuration.location)
    return ReportView(
        stage=configuration.location,
        status=state.status,
        blocker=state.blocker,
        waiting_on=waiting_on,
        outstanding=outstanding,
        paused=paused,
    )


SUPPLIER_SLA_BUSINESS_DAYS = 10
"""How long the opening notice gives the supplier to return its materials."""

_SUPPLIER_OWED = frozenset(
    {OutstandingCondition.MISSING, OutstandingCondition.REPLACEMENT_REQUIRED}
)


def is_overdue(view: ReportView, opened_day: int, day: int) -> bool:
    """Whether the supplier has run past the stated window on material still owed.

    Both inputs are visible: the opening notice states the window, and its day is the
    first day the obligation appears.  A case waiting on internal review is not overdue.
    """
    return day - opened_day >= SUPPLIER_SLA_BUSINESS_DAYS and any(
        item.condition in _SUPPLIER_OWED for item in view.outstanding
    )
