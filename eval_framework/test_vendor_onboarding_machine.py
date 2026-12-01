from dataclasses import replace

import pytest

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.action_expressions import (
    ActionFromEvent,
)

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.kernel.expressions import (
    EventRevisionMeetsRequired,
    InvalidateEventRevision,
    SetVersionFromEvent,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Channel,
    EventKind,
    FactSubject,
    MachineConfiguration,
    MachineEvent,
    OutstandingCondition,
    PaymentRegisters,
    RiskRegisters,
    RecipientClass,
    SupplierRegisters,
    Situation,
    TransitionRole,
    VersionState,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
    machine_for,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    generate_world,
)
from eval_framework.benchmarks.onboarding.kernel.queueing import QueueingKnobs
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    project_report_view,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    action_dependency_certificate_for_event,
    counterfactual_action_dependency_certificate_for_event,
    step_for_event,
)


def test_business_families_use_nonempty_typed_registers() -> None:
    expected = {
        "supplier_onboarding": SupplierRegisters,
        "payment_cleanup": PaymentRegisters,
        "risk_audit": RiskRegisters,
    }
    for family in all_families():
        machine = machine_for(family.family_id)
        assert machine.register_type is expected[family.family_id]
        assert isinstance(machine.initial_registers, expected[family.family_id])
        assert machine.registers


def test_same_supplier_event_uses_prior_registers_to_change_action() -> None:
    machine = machine_for("supplier_onboarding")
    born = step(
        machine,
        initial_configuration(machine),
        MachineEvent(EventKind.WORKSTREAM_OPENED),
    )
    current = born.configuration
    event = MachineEvent(
        EventKind.FACT_RECEIVED,
        FactSubject.BANK_ARTIFACT,
        revision=1,
    )
    incomplete = step(machine, current, event)
    prior_with_identity = MachineConfiguration(
        current.location,
        replace(
            current.registers,
            identity_artifact=VersionState(required=1, received=1),
        ),
    )
    complete = step(machine, prior_with_identity, event)
    assert incomplete.candidate_action != complete.candidate_action
    assert "identity_artifact.received" in complete.register_reads
    assert "bank_artifact.received" in complete.register_reads
    assert "bank_artifact.received" in complete.register_writes


def test_terminal_states_have_no_outgoing_rules() -> None:
    for family in all_families():
        machine = machine_for(family.family_id)
        terminal = {state.situation for state in machine.states if state.terminal}
        assert terminal
        assert not any(
            rule.from_situation in terminal
            for rule in machine.transitions
            if rule.role is not TransitionRole.BIRTH
        )


def test_version_state_enforces_monotone_local_invariants() -> None:
    assert VersionState(required=2, received=2, approved=1).current_received
    assert not VersionState(required=1, received=2, approved=1).current_approved
    assert VersionState(required=1, received=2, approved=2).current_approved
    assert not VersionState(
        required=2,
        received=2,
        approved=1,
        invalidated=frozenset({2}),
    ).current_received
    with pytest.raises(ValueError, match="approved version"):
        VersionState(required=1, received=1, approved=2)


def test_step_rejects_noncausal_version_and_epoch_events() -> None:
    supplier = machine_for("supplier_onboarding")
    born = step(
        supplier,
        initial_configuration(supplier),
        MachineEvent(EventKind.WORKSTREAM_OPENED),
    ).configuration
    with pytest.raises(ValueError, match="does not advance required revision"):
        step(
            supplier,
            born,
            MachineEvent(
                EventKind.REQUIREMENT_REVISED,
                FactSubject.IDENTITY_ARTIFACT,
                revision=1,
                epoch=1,
            ),
        )

    payment = machine_for("payment_cleanup")
    escalated = MachineConfiguration(
        Situation.PAY_AP_ESCALATION,
        PaymentRegisters(review_epoch=2),
    )
    with pytest.raises(ValueError, match="is behind review epoch 2"):
        step(
            payment,
            escalated,
            MachineEvent(EventKind.INTERNAL_DECISION, epoch=1),
        )


def test_step_rejects_business_and_control_events_that_change_nothing() -> None:
    supplier = machine_for("supplier_onboarding")
    born = step(
        supplier,
        initial_configuration(supplier),
        MachineEvent(EventKind.WORKSTREAM_OPENED),
    ).configuration
    received = step(
        supplier,
        born,
        MachineEvent(
            EventKind.FACT_RECEIVED,
            FactSubject.IDENTITY_ARTIFACT,
            revision=1,
            epoch=1,
        ),
    ).configuration
    with pytest.raises(ValueError, match="does not change business state"):
        step(
            supplier,
            received,
            MachineEvent(
                EventKind.FACT_RECEIVED,
                FactSubject.IDENTITY_ARTIFACT,
                revision=1,
                epoch=1,
            ),
        )
    with pytest.raises(ValueError, match="not paused"):
        step(
            supplier,
            born,
            MachineEvent(EventKind.RESUME_REQUESTED, epoch=1),
        )


def test_action_expression_projects_visible_event_parameters() -> None:
    configuration = MachineConfiguration(None, SupplierRegisters())
    event = MachineEvent(
        EventKind.FACT_RECEIVED,
        FactSubject.IDENTITY_ARTIFACT,
        revision=3,
        epoch=2,
    )
    expression = ActionFromEvent(
        Channel.EXTERNAL_EMAIL,
        RecipientClass.SUPPLIER_EXTERNAL,
        ActionOperation.REQUEST_REPLACEMENT,
    )
    requirement = expression.evaluate(configuration, event, configuration)
    assert requirement.subject is FactSubject.IDENTITY_ARTIFACT
    assert requirement.operation is ActionOperation.REQUEST_REPLACEMENT
    assert requirement.revision == 3
    assert requirement.epoch == 2


def test_version_guard_and_updates_use_nested_register_paths() -> None:
    registers = replace(SupplierRegisters(), identity_artifact=VersionState(required=2))
    event = MachineEvent(
        EventKind.FACT_RECEIVED,
        FactSubject.IDENTITY_ARTIFACT,
        revision=2,
    )
    assert EventRevisionMeetsRequired("identity_artifact").evaluate(registers, event)
    received = SetVersionFromEvent("identity_artifact", "received").apply(
        registers, event
    )
    assert received.identity_artifact.current_received
    invalidated = InvalidateEventRevision("identity_artifact").apply(received, event)
    assert not invalidated.identity_artifact.current_received


def test_supplier_revision_notifies_stale_submitted_epoch() -> None:
    machine = machine_for("supplier_onboarding")
    current = MachineConfiguration(
        Situation.SUP_PROGRESSION,
        SupplierRegisters(
            identity_artifact=VersionState(required=1, received=1, approved=1),
            bank_artifact=VersionState(required=1, received=1, approved=1),
            review_epoch=2,
            submitted_epoch=1,
        ),
    )
    result = step(
        machine,
        current,
        MachineEvent(
            EventKind.REQUIREMENT_REVISED,
            FactSubject.IDENTITY_ARTIFACT,
            revision=2,
            epoch=3,
        ),
    )
    assert result.candidate_action.operation is ActionOperation.NOTIFY_STALE
    assert result.candidate_action.epoch == 1
    assert result.configuration.location is Situation.SUP_FOLLOWUP_DUE


def test_payment_current_entity_turns_stale_verification_into_mismatch() -> None:
    machine = machine_for("payment_cleanup")
    current = MachineConfiguration(
        Situation.PAY_AP_REVIEW,
        PaymentRegisters(
            legal_entity_profile=VersionState(required=2, received=2, approved=2),
            bank_check=VersionState(required=1, received=1, approved=1),
            tax_check=VersionState(required=1, received=1, approved=1),
            bank_check_verified_against_legal_entity_profile=1,
            tax_check_verified_against_legal_entity_profile=2,
            review_epoch=2,
        ),
    )
    result = step(
        machine,
        current,
        MachineEvent(EventKind.INTERNAL_DECISION, epoch=2),
    )
    assert result.candidate_action.operation is ActionOperation.ESCALATE_MISMATCH
    assert result.candidate_action.subject is FactSubject.BANK_CHECK
    assert result.configuration.location is Situation.PAY_AP_ESCALATION


def test_payment_unapproved_checks_are_reviewed_before_verification() -> None:
    machine = machine_for("payment_cleanup")
    current = MachineConfiguration(
        Situation.PAY_AP_ESCALATION,
        PaymentRegisters(
            legal_entity_profile=VersionState(required=1, received=1),
            bank_check=VersionState(required=1, received=1),
            tax_check=VersionState(required=1, received=1),
            review_epoch=1,
        ),
    )
    result = step(
        machine,
        current,
        MachineEvent(
            EventKind.FACT_APPROVED,
            FactSubject.LEGAL_ENTITY_PROFILE,
            revision=1,
            epoch=1,
        ),
    )
    assert result.configuration.location is Situation.PAY_AP_REVIEW
    assert result.candidate_action.operation is ActionOperation.SUBMIT_REVIEW
    assert result.candidate_action.subject is FactSubject.BANK_CHECK
    report = project_report_view("payment_cleanup", result.configuration)
    assert all(
        item.condition is not OutstandingCondition.VERIFICATION_STALE
        for item in report.outstanding
    )


@pytest.mark.parametrize(
    ("event", "expected_subject", "expected_revision"),
    (
        (
            MachineEvent(
                EventKind.FACT_INVALIDATED,
                FactSubject.LEGAL_ENTITY_PROFILE,
                revision=2,
                epoch=2,
            ),
            FactSubject.LEGAL_ENTITY_PROFILE,
            2,
        ),
        (
            MachineEvent(
                EventKind.FACT_INVALIDATED,
                FactSubject.BANK_CHECK,
                revision=1,
                epoch=2,
            ),
            FactSubject.BANK_CHECK,
            1,
        ),
        (
            MachineEvent(
                EventKind.REQUIREMENT_REVISED,
                FactSubject.LEGAL_ENTITY_PROFILE,
                revision=3,
                epoch=3,
            ),
            FactSubject.LEGAL_ENTITY_PROFILE,
            3,
        ),
    ),
)
def test_payment_material_gap_precedes_stale_action_but_report_keeps_stale_item(
    event, expected_subject, expected_revision
) -> None:
    machine = machine_for("payment_cleanup")
    current = MachineConfiguration(
        Situation.PAY_AP_ESCALATION,
        PaymentRegisters(
            legal_entity_profile=VersionState(required=2, received=2),
            bank_check=VersionState(required=1, received=1),
            tax_check=VersionState(required=1, received=1, approved=1),
            tax_check_verified_against_legal_entity_profile=1,
            review_epoch=2,
        ),
    )
    result = step(machine, current, event)
    assert result.configuration.location is Situation.PAY_WAITING_DOCS
    assert result.candidate_action.operation is ActionOperation.REQUEST_REPLACEMENT
    assert result.candidate_action.subject is expected_subject
    assert result.candidate_action.revision == expected_revision
    report = project_report_view("payment_cleanup", result.configuration)
    assert OutstandingCondition.VERIFICATION_STALE in {
        item.condition for item in report.outstanding
    }


def test_invalidation_requires_the_latest_visible_received_revision() -> None:
    machine = machine_for("supplier_onboarding")
    born = step(
        machine,
        initial_configuration(machine),
        MachineEvent(EventKind.WORKSTREAM_OPENED),
    ).configuration

    with pytest.raises(ValueError, match="not the latest visible received revision"):
        step(
            machine,
            born,
            MachineEvent(
                EventKind.FACT_INVALIDATED,
                FactSubject.IDENTITY_ARTIFACT,
                revision=1,
                epoch=1,
            ),
        )


def test_payment_stale_check_escalates_once_all_subjects_are_current_received() -> None:
    machine = machine_for("payment_cleanup")
    current = MachineConfiguration(
        Situation.PAY_AP_ESCALATION,
        PaymentRegisters(
            legal_entity_profile=VersionState(required=2, received=2),
            bank_check=VersionState(required=1, received=1),
            tax_check=VersionState(required=1, received=1, approved=1),
            tax_check_verified_against_legal_entity_profile=1,
            review_epoch=2,
        ),
    )
    result = step(
        machine,
        current,
        MachineEvent(EventKind.INTERNAL_DECISION, epoch=2),
    )
    assert result.configuration.location is Situation.PAY_AP_ESCALATION
    assert result.candidate_action.subject is FactSubject.TAX_CHECK
    report = project_report_view("payment_cleanup", result.configuration)
    assert OutstandingCondition.VERIFICATION_STALE in {
        item.condition for item in report.outstanding
    }


@pytest.mark.parametrize(
    "subject",
    (
        FactSubject.LEGAL_ENTITY_PROFILE,
        FactSubject.BANK_CHECK,
        FactSubject.TAX_CHECK,
    ),
)
def test_payment_revision_requests_missing_without_received_history(
    subject,
) -> None:
    machine = machine_for("payment_cleanup")
    born = step(
        machine,
        initial_configuration(machine),
        MachineEvent(EventKind.WORKSTREAM_OPENED),
    ).configuration
    result = step(
        machine,
        born,
        MachineEvent(
            EventKind.REQUIREMENT_REVISED,
            subject,
            revision=2,
            epoch=2,
        ),
    )
    assert result.candidate_action.operation is ActionOperation.REQUEST_MISSING
    assert result.candidate_action.subject is subject
    assert result.candidate_action.revision == 2
    assert result.candidate_action.epoch == 2


def test_risk_exception_covers_only_its_epoch_then_becomes_stale() -> None:
    machine = machine_for("risk_audit")
    current = MachineConfiguration(
        Situation.RISK_EXCEPTION,
        RiskRegisters(
            control_a=VersionState(required=1, received=1),
            control_b=VersionState(required=1, received=1),
            finding_a_open=True,
            finding_b_open=False,
            exception_epoch=2,
            review_epoch=2,
        ),
    )
    covered = step(
        machine,
        current,
        MachineEvent(EventKind.FACT_APPROVED, FactSubject.CONTROL_B, 1, 2),
    )
    assert covered.candidate_action.operation is ActionOperation.ADVANCE
    stale = step(
        machine,
        covered.configuration,
        MachineEvent(EventKind.REQUIREMENT_REVISED, FactSubject.CONTROL_A, 2, 3),
    )
    assert stale.candidate_action.operation is ActionOperation.NOTIFY_STALE
    assert stale.candidate_action.epoch == 2


def test_risk_ready_review_uses_subjectless_advance_not_submit_review() -> None:
    machine = machine_for("risk_audit")
    current = MachineConfiguration(
        Situation.RISK_SECURITY_REVIEW,
        RiskRegisters(
            control_a=VersionState(required=1, received=1, approved=1),
            control_b=VersionState(required=1, received=1, approved=1),
            finding_a_open=False,
            finding_b_open=False,
            review_epoch=1,
        ),
    )
    result = step(
        machine,
        current,
        MachineEvent(
            EventKind.FACT_APPROVED,
            FactSubject.CONTROL_A,
            revision=2,
            epoch=1,
        ),
    )
    assert result.configuration.location is Situation.RISK_SECURITY_REVIEW
    assert result.candidate_action.operation is ActionOperation.ADVANCE
    assert result.candidate_action.subject is None
    assert result.candidate_action.revision is None
    assert result.candidate_action.epoch == 1


def test_every_action_binds_the_incremented_case_epoch() -> None:
    machine = machine_for("supplier_onboarding")
    opened = step(
        machine,
        initial_configuration(machine),
        MachineEvent(EventKind.WORKSTREAM_OPENED),
    )
    assert opened.configuration.registers.case_epoch == 1
    assert opened.candidate_action.epoch == 1

    received = step(
        machine,
        opened.configuration,
        MachineEvent(
            EventKind.FACT_RECEIVED,
            FactSubject.IDENTITY_ARTIFACT,
            revision=1,
            epoch=1,
        ),
    )
    assert received.configuration.registers.case_epoch == 2
    assert received.candidate_action.epoch == 2


def test_action_dependency_certificate_is_a_strict_full_prefix_ladder() -> None:
    world = generate_world(
        9828,
        7,
        QueueingKnobs(arrival_rate=2, lifecycle_budget=7, density=0.5),
    )
    for obligation in world.obligations:
        events = world.events_for_obligation(obligation.obligation_id)
        for index, event in enumerate(events):
            outcome = step_for_event(world, event)
            if outcome.candidate_action is None:
                # A pause or resume takes no Action but still advances the case epoch,
                # so it stays a rung of every later Action's prefix.
                assert outcome.rule.role is TransitionRole.CLOSE or (
                    event.machine_event.kind
                    in {EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED}
                )
                continue
            certificate = action_dependency_certificate_for_event(world, event)
            assert certificate == tuple(item.event_id for item in events[: index + 1])
            assert (
                certificate
                == counterfactual_action_dependency_certificate_for_event(world, event)
            )
            assert len(certificate) == index + 1
