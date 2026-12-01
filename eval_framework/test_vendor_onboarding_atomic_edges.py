from dataclasses import fields

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.edge_cases import (
    export_edge_cases,
    generate_edge_cases,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    EventKind,
    FactSubject,
    PaymentRegisters,
    RiskRegisters,
    SupplierRegisters,
    VersionState,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    load_agent_policy,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
    machine_for,
)


def test_every_version_register_uses_the_canonical_fact_subject_name():
    expected = {
        SupplierRegisters: {
            FactSubject.IDENTITY_ARTIFACT.value,
            FactSubject.BANK_ARTIFACT.value,
        },
        PaymentRegisters: {
            FactSubject.LEGAL_ENTITY_PROFILE.value,
            FactSubject.BANK_CHECK.value,
            FactSubject.TAX_CHECK.value,
        },
        RiskRegisters: {
            FactSubject.CONTROL_A.value,
            FactSubject.CONTROL_B.value,
        },
    }
    for register_type, subjects in expected.items():
        version_fields = {
            field.name
            for field in fields(register_type)
            if isinstance(getattr(register_type(), field.name), VersionState)
        }
        assert version_fields == subjects


def test_each_atomic_edge_has_one_shortest_witness():
    cases = generate_edge_cases()
    all_edges = tuple(
        edge
        for family in all_families()
        for edge in machine_for(family.family_id).transitions
    )
    assert len(cases) == len(all_edges)
    assert {case.edge_id for case in cases} == {edge.rule_id for edge in all_edges}

    for case in cases:
        machine = machine_for(case.family_id)
        configuration = initial_configuration(machine)
        for event in case.visible_prefix:
            configuration = step(machine, configuration, event).configuration
        assert configuration == case.configuration_before
        outcome = step(machine, configuration, case.current_event)
        if case.current_event.kind in {
            EventKind.FACT_RECEIVED,
            EventKind.FACT_APPROVED,
            EventKind.FACT_INVALIDATED,
            EventKind.REQUIREMENT_REVISED,
            EventKind.INTERNAL_DECISION,
        }:
            assert outcome.configuration.registers != configuration.registers, (
                case.edge_id
            )
        assert outcome.rule.rule_id == case.edge_id
        assert outcome.configuration == case.configuration_after
        assert outcome.candidate_action == case.action
        assert len(case.visible_prefix) == case.witness_depth
        assert outcome.rule.policy_refs
        assert all(
            f"{{#{ref}}}" in load_agent_policy() for ref in outcome.rule.policy_refs
        )


def test_every_atomic_witness_is_causal_from_its_complete_visible_prefix():
    for case in generate_edge_cases():
        machine = machine_for(case.family_id)
        configuration = initial_configuration(machine)
        for event in (*case.visible_prefix, case.current_event):
            configuration = step(machine, configuration, event).configuration


def test_old_subject_aliases_do_not_exist_in_public_registers():
    aliases = {"identity", "bank", "legal_entity", "tax"}
    for family in all_families():
        machine = machine_for(family.family_id)
        assert aliases.isdisjoint(machine.context_fields)
        assert aliases.isdisjoint(
            field.name for field in fields(type(machine.initial_registers))
        )
        assert initial_configuration(machine).registers == machine.initial_registers


def test_exported_real_agent_cases_expose_no_expected_answer(tmp_path):
    cases = export_edge_cases(tmp_path)
    roots = tuple(tmp_path.iterdir())
    assert len(roots) == len(cases)
    assert all(
        {path.name for path in root.iterdir()}
        == {"POLICY.md", "VISIBLE_PREFIX.json", "CURRENT_EVENT.json"}
        for root in roots
    )
    policies = {(root / "POLICY.md").read_text() for root in roots}
    assert policies == {load_agent_policy()}
