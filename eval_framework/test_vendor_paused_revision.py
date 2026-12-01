from dataclasses import replace

import pytest

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import initial_configuration, step
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import EventKind, FactSubject, MachineConfiguration, MachineEvent, VersionState
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import machine_for


@pytest.mark.parametrize("family,subject,completion_register", [
    ("supplier_onboarding", FactSubject.BANK_ARTIFACT, "submitted_epoch"),
    ("payment_cleanup", FactSubject.TAX_CHECK, "completed_epoch"),
    ("risk_audit", FactSubject.CONTROL_B, "exception_epoch"),
])
@pytest.mark.parametrize("received", [0, 1])
@pytest.mark.parametrize("completed", [0, 1])
def test_paused_revision_updates_facts_without_an_action(family, subject, completion_register, received, completed):
    machine = machine_for(family)
    born = step(machine, initial_configuration(machine), MachineEvent(EventKind.WORKSTREAM_OPENED)).configuration
    registers = replace(born.registers, **{subject.value: VersionState(required=1, received=received), completion_register: completed})
    event = MachineEvent(EventKind.REQUIREMENT_REVISED, subject, revision=2, epoch=2)
    active = step(machine, MachineConfiguration(born.location, registers), event)
    paused = step(machine, MachineConfiguration(born.location, replace(registers, paused=True)), event)
    assert active.candidate_action is not None
    assert active.candidate_action.subject == subject
    assert paused.candidate_action is None
    assert paused.configuration.registers.paused
    assert getattr(paused.configuration.registers, subject.value).required == 2
    assert paused.configuration.registers.review_epoch == 2
    assert paused.configuration.registers.case_epoch == registers.case_epoch + 1
    # Pause only suppresses the Action: every business-state update is preserved.
    assert replace(paused.configuration.registers, paused=False) == active.configuration.registers
    assert paused.configuration.location == active.configuration.location
    resumed = step(machine, paused.configuration, MachineEvent(EventKind.RESUME_REQUESTED, epoch=2))
    assert resumed.candidate_action is None
    assert not resumed.configuration.registers.paused
    assert getattr(resumed.configuration.registers, subject.value).required == 2
