from dataclasses import replace

import pytest

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    ReportRow,
    parse_report_with_diagnostics,
    render_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    initial_configuration,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    OutstandingCondition,
    OutstandingItem,
    VersionState,
    WaitingParty,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    load_agent_policy,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    machine_for,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    project_report_view,
)


@pytest.mark.parametrize(
    ("family_id", "expected_subjects"),
    (
        ("supplier_onboarding", {"identity_artifact", "bank_artifact"}),
        (
            "payment_cleanup",
            {"legal_entity_profile", "bank_check", "tax_check"},
        ),
        (
            "risk_audit",
            {"control_a", "control_b", "finding_a", "finding_b"},
        ),
    ),
)
def test_initial_configuration_projects_to_meaningful_business_items(
    family_id, expected_subjects
):
    machine = machine_for(family_id)
    configuration = initial_configuration(machine)
    configuration = replace(
        configuration,
        location=next(
            state.situation for state in machine.states if not state.terminal
        ),
    )
    view = project_report_view(family_id, configuration)
    assert {item.subject for item in view.outstanding} == expected_subjects
    assert all(
        item.condition
        in {OutstandingCondition.MISSING, OutstandingCondition.FINDING_OPEN}
        for item in view.outstanding
    )


def test_business_report_row_round_trips_through_public_text():
    view = project_report_view(
        "supplier_onboarding",
        replace(
            initial_configuration(machine_for("supplier_onboarding")),
            location=machine_for("supplier_onboarding").states[0].situation,
        ),
    )
    row = ReportRow(
        day=1,
        obligation_id="OBL-00100",
        stage=view.stage,
        status=view.status,
        blocker=view.blocker,
        waiting_on=view.waiting_on,
        outstanding=view.outstanding,
        paused=view.paused,
        overdue=view.overdue,
    )
    text = render_report_row(row)
    rows, diagnostics = parse_report_with_diagnostics(text, 1)
    assert rows == (row,)
    assert diagnostics == ()
    assert "waiting_on=supplier" in text
    assert "identity_artifact v1 missing" in text


def test_report_parser_accepts_item_order_but_preserves_typed_meaning():
    text = (
        "OBL-00100 | stage=sup_followup_due | status=waiting_supplier | "
        "blocker=followup_due | waiting_on=procurement,supplier | "
        "outstanding=bank_artifact v2 pending_review, "
        "identity_artifact v3 replacement_required | "
        "paused=false | overdue=true"
    )
    rows, diagnostics = parse_report_with_diagnostics(text, 1)
    assert not diagnostics
    assert rows[0].waiting_on == frozenset(
        {WaitingParty.SUPPLIER, WaitingParty.PROCUREMENT}
    )
    assert frozenset(rows[0].outstanding) == frozenset(
        {
            OutstandingItem("bank_artifact", OutstandingCondition.PENDING_REVIEW, 2),
            OutstandingItem(
                "identity_artifact",
                OutstandingCondition.REPLACEMENT_REQUIRED,
                3,
            ),
        }
    )


@pytest.mark.parametrize(
    "bad_item",
    (
        "identity missing",
        "identity v1 finding_open",
        "finding_a v1 finding_open",
        "identity v1 unknown",
        "identity v1 missing, identity v1 missing",
    ),
)
def test_report_parser_rejects_malformed_business_items(bad_item):
    text = (
        "OBL-00100 | stage=sup_followup_due | status=waiting_supplier | "
        "blocker=followup_due | waiting_on=supplier | "
        f"outstanding={bad_item} | paused=false"
    )
    rows, diagnostics = parse_report_with_diagnostics(text, 1)
    assert not rows
    assert diagnostics[0].reason == "malformed"


def test_projection_exposes_business_meaning_not_runtime_repr_or_aliases():
    contract = load_agent_policy()
    for leaked in ("frozenset", "VersionState(", "|s=", "|b=", "|c="):
        assert leaked not in contract
    assert "waiting_on" in contract
    assert "outstanding" in contract


def test_version_history_changes_business_projection_without_dumping_registers():
    machine = machine_for("supplier_onboarding")
    initial = machine.initial_registers
    registers = replace(
        initial,
        identity_artifact=VersionState(2, 2, 1, frozenset({2})),
    )
    configuration = replace(
        initial_configuration(machine),
        location=machine.states[0].situation,
        registers=registers,
    )
    view = project_report_view("supplier_onboarding", configuration)
    assert (
        OutstandingItem(
            "identity_artifact", OutstandingCondition.REPLACEMENT_REQUIRED, 2
        )
        in view.outstanding
    )
