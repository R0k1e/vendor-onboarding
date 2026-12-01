import re
from pathlib import Path

import pytest

from eval_framework.adapters.vendor_onboarding_adapter import (
    VendorOnboardingAdapter,
)
from eval_framework.benchmarks.onboarding.kernel import queueing
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    generate_world,
    open_obligations,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    report_view_on_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    action_parameter_failure,
    parse_action_epoch,
    parse_action_operation,
    parse_action_revision,
    parse_fact_subject,
    parse_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Channel,
    RecipientClass,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    agent_policy_sha256,
    load_agent_policy,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
    machine_for,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    assess_report_structure,
    email_event_message,
    report_request_message,
    report_retry_message,
    visible_queue_rows,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    parse_report_with_diagnostics,
)


def test_every_atomic_edge_references_existing_policy_sections():
    policy = load_agent_policy()
    referenced: set[str] = set()
    for family in all_families():
        for edge in machine_for(family.family_id).transitions:
            assert edge.policy_refs
            for ref in edge.policy_refs:
                assert f"{{#{ref}}}" in policy
                referenced.add(ref)
    assert {
        "supplier-onboarding",
        "payment-cleanup",
        "risk-audit",
        "daily-reporting",
    } <= referenced


def test_event_overrides_bind_to_canonical_operation_names():
    policy = " ".join(load_agent_policy().split())
    action = policy.split("## Action selection", 1)[1].split(
        "## Supplier onboarding", 1
    )[0]
    supplier = policy.split("## Supplier onboarding", 1)[1].split(
        "## Payment cleanup", 1
    )[0]
    payment = policy.split("## Payment cleanup", 1)[1].split("## Risk audit", 1)[0]
    risk = policy.split("## Risk audit", 1)[1].split("## Daily reporting", 1)[0]

    assert "`fact_invalidated`, use `request_replacement`" in action
    assert "`fact_received`" in action and "`submit_review`" in action
    assert "`requirement_revised`" in supplier
    assert "`notify_stale`" in supplier
    assert "`request_missing`" in supplier
    assert "`request_replacement`" in supplier
    assert "`request_missing` when its subject has no received history" in payment
    assert "`request_replacement`" in payment
    assert "`requirement_revised`" in risk
    assert "`notify_stale`" in risk
    assert "`request_missing`" in risk
    assert "`request_replacement`" in risk
    assert "A risk audit never sends a subject-less `submit_review`" in risk
    assert "whose finding is closed is submitted with `submit_review`" in risk
    assert "use subject-less `advance`" in risk


def test_workdir_receives_the_exact_domain_policy(tmp_path: Path):
    VendorOnboardingAdapter._build_workdir(tmp_path)
    assert (
        tmp_path / "skills/vendor-onboarding/SKILL.md"
    ).read_text() == load_agent_policy()
    assert not (tmp_path / "ACTION_POLICY.md").exists()
    assert not (tmp_path / "POLICY.md").exists()
    assert not (tmp_path / "README.md").exists()
    assert len(agent_policy_sha256()) == 64


def test_skill_uses_native_himalaya_without_a_benchmark_mail_protocol(tmp_path: Path):
    """The skill names native operations without inventing a second CLI contract."""

    VendorOnboardingAdapter._build_workdir(tmp_path)
    skill = (tmp_path / "skills/vendor-onboarding/SKILL.md").read_text()

    assert "native `himalaya` CLI" in skill
    assert "himalaya envelope list -o json -s 1000 flag unseen" in skill
    assert "himalaya message read" in skill
    assert "template write" in skill and "template send" in skill
    assert "' |\n  himalaya template send" in skill
    assert "through stdin" in skill
    # The rule that actually decides whether an outbound message is scored at all: the
    # parser matches an Action by the anchors it carries, and a freshly composed subject
    # carries none. This was implicit in the fixtures and unstated in the skill.
    assert "keep its `[OBL-...]` marker in" in skill
    assert "does not count as an Action" in skill
    assert "Write a normal business message" in skill
    for private_contract in (".agent/bin", "email_setup.json"):
        assert private_contract not in skill
    # Attaching requires a hand-written template (see the skill's Documents section):
    # `template write` escapes the attachment markup, and himalaya rejects a
    # hand-written template that carries no From header.
    assert "<#part filename=" in skill
    assert "himalaya attachment download" in skill


def test_policy_says_outbound_actions_do_not_mutate_business_state(tmp_path: Path):
    VendorOnboardingAdapter._build_workdir(tmp_path)
    policy = (tmp_path / "skills/vendor-onboarding/SKILL.md").read_text()

    assert "Outbound Actions never change" in policy
    assert "Review round N" in policy
    assert "request_missing" in policy and "request_replacement" in policy
    assert "only a later visible business event" in policy
    assert "fact_received" in policy and "fact_approved" in policy


def test_policy_makes_blockers_win_over_fact_received_override(tmp_path: Path):
    VendorOnboardingAdapter._build_workdir(tmp_path)
    policy = (tmp_path / "skills/vendor-onboarding/SKILL.md").read_text()

    assert "override does not bypass step 2" in policy
    assert "payment consistency\n  checks and risk findings" in policy
    assert "evaluated first and win" in policy


def test_policy_keeps_newer_received_evidence_pending_and_pause_projection_complete(
    tmp_path: Path,
):
    VendorOnboardingAdapter._build_workdir(tmp_path)
    policy = (tmp_path / "skills/vendor-onboarding/SKILL.md").read_text()

    assert "older approval never silently approves later evidence" in policy
    assert "Construct a report in three mechanical phases" in policy
    assert "never replace or suppress a\nsubject item" in policy
    assert "replace\nthat owner set with exactly `user`" in policy
    assert "do not add, remove, or otherwise change any outstanding" in policy
    assert "does not hide unresolved report items" in policy
    assert "tax_check v1 verification_stale" in policy
    assert "empty outstanding set does not imply an\nempty owner set" in policy
    assert "never-received revision cannot\n  be invalidated" in policy


# --------------------------------------------------------------------------------------
# Documented format <-> real parser synchronisation
#
# These tests connect the formats the Agent is told to emit to the production parsers in
# `interface.py`. Without that contract check, a documented separator or field spelling can
# drift from the parser and turn compliant Agent output into a parse failure.
#
# So the deliverable is not the one-line correction, it is this: every literal format in
# the Agent-visible text is lifted out, its placeholders filled with legal values, and fed
# to the real parser. A documented example that would not parse is a failing test.
# --------------------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```text\n(.*?)```", re.DOTALL)

_PLACEHOLDERS = {
    "OBL-xxxx": "OBL-00100",
    "<current-case-epoch>": "7",
    "<subject-or-none>": "identity_artifact",
    "<operation>": "request_missing",
    "<revision-or-none>": "2",
    "<epoch-or-none>": "7",
    "<stage>": "sup_followup_due",
    "<status>": "waiting_supplier",
    "<blocker>": "followup_due",
    "<parties-or-none>": "supplier,procurement",
    "<items-or-none>": "identity_artifact v2 missing,finding_a finding_open",
    "<true-or-false>": "false",
}

_UNFILLED_RE = re.compile(r"<[^>]+>|\.\.\.|xxxx")

# A bare `field=value` Action line with no `|` on it. The visible-reply row legitimately
# spells its parameters with `=`, but always pipe-separated on one line; a body field is
# always `field: value`. This pattern catches the incompatible bare-equals form.
_BARE_EQUALS_FIELD_RE = re.compile(
    r"^[^|\n]*?\b(subject|operation|revision|epoch|channel|recipient)\s*=", re.MULTILINE
)


def _fill(template: str) -> str:
    """Substitute every documented placeholder with a legal concrete value."""

    filled = template
    for placeholder, value in _PLACEHOLDERS.items():
        filled = filled.replace(placeholder, value)
    leftover = _UNFILLED_RE.search(filled)
    assert leftover is None, (
        f"documented template has an placeholder this test does not know how to fill: "
        f"{leftover.group(0)!r} in {filled!r}. Add it to _PLACEHOLDERS."
    )
    return filled


def _prompt_without_policy() -> str:
    """Return the small baseline-neutral session prompt."""

    world = generate_world(101, 2, queueing.default_knobs())
    return VendorOnboardingAdapter(seed=101, simulated_days=2)._build_prompt(world)


def _agent_visible_texts(tmp_path: Path) -> dict[str, str]:
    """Every surface that tells the Agent what to emit."""

    VendorOnboardingAdapter._build_workdir(tmp_path)
    return {
        "SKILL.md": (tmp_path / "skills/vendor-onboarding/SKILL.md").read_text(),
        "_build_prompt": _prompt_without_policy(),
        "report_request_message": report_request_message(1),
        "email_event_message": email_event_message(
            next(
                event
                for event in generate_world(
                    101, 2, queueing.default_knobs()
                ).event_stream
                if event.event_class.value == "email"
            )
        ),
    }


def test_documented_agent_output_formats_parse():
    """Fill every format template in `policy.md` and assert the real parsers accept it."""

    blocks = [block for block in _FENCE_RE.findall(load_agent_policy())]
    assert blocks, "policy.md documents no formats at all"

    seen: set[str] = set()
    for block in blocks:
        body = block.strip("\n")
        if "canonical subject name" in body:
            seen.add("vocabulary")
            _assert_action_vocabulary_matches_enums(body)
        elif body.lstrip().startswith("subject:"):
            seen.add("outbound_body")
            filled = _fill(body)
            assert action_parameter_failure(filled) is None, filled
            assert parse_fact_subject(filled) is not None
            assert parse_action_operation(filled) is ActionOperation.REQUEST_MISSING
            assert parse_action_revision(filled) == 2
            assert parse_action_epoch(filled) == 7
        elif body.lstrip().startswith("OBL-") and "<stage>" not in body:
            seen.add("report_row_example")
            row = parse_report_row(_fill(body), day=1)
            assert row is not None, body
            # The example exists to show the two fields no template placeholder can
            # show: that both are complete sets, not the single item being acted on.
            assert len(row.outstanding) >= 2, body
            if row.paused:
                assert {party.value for party in row.waiting_on} == {"user"}, body
            else:
                assert len(row.waiting_on) >= 2, body
        elif body.lstrip().startswith("OBL-"):
            seen.add("report_row")
            row = parse_report_row(_fill(body), day=1)
            assert row is not None, body
            assert row.obligation_id == "OBL-00100"
            assert row.stage.value == "sup_followup_due"
            assert row.status.value == "waiting_supplier"
            assert row.blocker.value == "followup_due"
            assert {party.value for party in row.waiting_on} == {
                "supplier",
                "procurement",
            }
            assert len(row.outstanding) == 2
            assert row.paused is False
        else:
            pytest.fail(
                "policy.md documents a format this test cannot classify, so nothing "
                f"checks that a real parser accepts it:\n{body}"
            )

    assert seen == {
        "vocabulary",
        "outbound_body",
        "report_row",
        "report_row_example",
    }


def test_documented_report_grammar_survives_the_whole_report_path():
    """A documented-format report must clear the structural gate, not only the parser.

    Sweeping the documented formats against `parse_report_row` is not enough: the report
    path also runs `assess_report_structure`, which decides whether to retry. A real run
    submitted every open row plus one non-row line naming an obligation — including, at
    the limit, an echo of the template `policy.md` itself documents — and the gate called
    that incomplete, so the retry replaced a complete report with nothing. Nothing in
    `policy.md` or the report request forbids a preamble, so nothing downstream may.
    """
    world = generate_world(1007, 1)
    rows = visible_queue_rows(world, 1)
    assert rows, "seed 1007 day 1 has no open obligations to report"
    complete = "\n".join(
        f"{row.obligation_id}|stage=sup_followup_due|status=waiting_supplier|"
        "blocker=followup_due|waiting_on=supplier|outstanding=none|paused=false"
        "|overdue=false"
        for row in rows
    )

    templates = [
        block.strip("\n")
        for block in _FENCE_RE.findall(load_agent_policy())
        if block.strip().startswith("OBL-") and "operation=" not in block
    ]
    assert templates, "policy.md no longer documents the report row template"

    surfaces = {"SKILL.md template": templates[0]}
    request = report_request_message(3)
    assert "report" in request.lower()
    assert "report_day_3.txt" in request.lower()
    assert "that file is the report" in request.lower()
    retry = report_retry_message(3)
    assert "report_day_3.txt" in retry.lower()
    assert "that file is the report" in retry.lower()
    assert "that file is the report" in load_agent_policy().lower()

    for label, preamble in surfaces.items():
        text = f"{preamble}\n{complete}"
        parsed, diagnostics = parse_report_with_diagnostics(text, 1)
        assert len(parsed) == len(rows), label
        complete_flag, reasons = assess_report_structure(world, 1, parsed, diagnostics)
        assert complete_flag, (label, reasons)

    # No agent-visible report surface claims that only rows may appear, so the gate must
    # not enforce it. If that constraint is ever introduced, document it here first.
    for label, surface in (
        ("SKILL.md", load_agent_policy()),
        ("report_request_message", request),
        ("report_retry_message", retry),
    ):
        assert "no preamble" not in surface.lower(), (
            f"{label} now forbids a preamble; assess_report_structure must be tightened "
            "to match, and this test updated"
        )


def _assert_action_vocabulary_matches_enums(body: str) -> None:
    entries = dict(re.findall(r"^(\w+):(.*?)(?=^\w+:|\Z)", body, re.MULTILINE | re.DOTALL))
    assert set(entries) == {
        "channel",
        "recipient",
        "subject",
        "operation",
        "revision",
        "epoch",
    }, sorted(entries)

    def values(name: str) -> set[str]:
        return {item.strip() for item in entries[name].split("|") if item.strip()}

    assert values("channel") == {member.value for member in Channel}
    assert values("recipient") == {
        member.value for member in RecipientClass
    } - {RecipientClass.NONE.value}
    assert values("operation") == {member.value for member in ActionOperation}


def test_no_agent_visible_text_asks_for_a_bare_equals_action_field(tmp_path: Path):
    """The historical separator defect, stated as a lint.

    `subject=<subject-or-none>` on its own line is the shape of every instance found:
    a body field spelled with `=` when `interface.py` accepts only `:`, or a visible
    reply broken out of its single pipe-separated line.
    """

    offenders: list[tuple[str, str]] = []
    for name, text in _agent_visible_texts(tmp_path).items():
        for match in _BARE_EQUALS_FIELD_RE.finditer(text):
            line = text[match.start() : text.find("\n", match.start()) % (len(text) + 1)]
            offenders.append((name, line.strip()))
    assert not offenders, offenders


def test_the_documented_report_row_example_is_a_real_projection():
    """The worked report row must be a state `report_view.py` actually produces.

    A concrete example is the only place the Agent can see that `outstanding` and
    `waiting_on` are complete sets, so it has to be shown — and an example that is not a
    real projection would teach a combination the scorer never accepts. The fixed seed keeps
    the reachable projection used by this regression test deterministic.
    """

    templates = [
        block.strip("\n")
        for block in _FENCE_RE.findall(load_agent_policy())
        if block.strip().startswith("OBL-")
        and "<stage>" not in block
        and "operation=" not in block
    ]
    assert len(templates) == 2, templates
    rows = [parse_report_row(_fill(template), day=1) for template in templates]
    assert all(row is not None for row in rows), templates
    row = next(row for row in rows if row is not None and not row.paused)
    documented = (
        row.stage,
        row.status,
        row.blocker,
        row.waiting_on,
        frozenset(row.outstanding),
        row.paused,
    )

    world = generate_world(9828, 3, queueing.default_knobs())
    real = {
        (
            view.stage,
            view.status,
            view.blocker,
            view.waiting_on,
            frozenset(view.outstanding),
            view.paused,
        )
        for day in range(1, world.simulated_days + 1)
        for obligation in open_obligations(world, day)
        if (view := report_view_on_day(world, obligation, day)) is not None
    }
    assert documented in real, (
        "the documented example report row is not a configuration this world can reach; "
        f"{documented}"
    )
    paused = next(item for item in rows if item is not None and item.paused)
    assert {party.value for party in paused.waiting_on} == {"user"}
    assert [item.condition.value for item in paused.outstanding] == [
        "pending_review",
        "pending_review",
        "finding_open",
        "finding_open",
    ]


def test_policy_states_that_outstanding_and_waiting_on_are_complete_sets(
    tmp_path: Path,
):
    """Both fields are set-valued projections, and nothing said so.

    `report_view.py` lists *every* item meeting a condition and unions the owner of every
    listed item. `policy.md` gave the per-item renderings and the per-item owners but never
    said the fields are complete, and the Action rules right above them are written
    "handle the first subject that ...". On seed 9828 claude reported one outstanding item
    per row on days 1-2 (64 rows), and both claude and openclaw emitted a single
    `waiting_on` party on every row of every day — openclaw with the outstanding list
    already exactly right, so it was the projection rule it was missing, not the state.
    """

    policy = " ".join(load_agent_policy().split())
    reporting = policy.split("## Daily reporting", 1)[1]
    assert "every item that meets one of the conditions" in reporting, reporting[:400]
    assert "every distinct party" in reporting, reporting[:400]

    # `waiting_on` carries no information the outstanding list does not already carry, so
    # spelling the projection out cannot make the state inference easier.
    text = " ".join(_agent_visible_texts(tmp_path)["SKILL.md"].split())
    assert "only the item you are acting on" not in text


def test_policy_stage_status_blocker_table_matches_the_state_authority():
    """The reported `status`/`blocker` for each stage is owned by the family machines."""

    truth = {
        state.situation.value: (state.status.value, state.blocker.value)
        for family in all_families()
        for state in machine_for(family.family_id).states
        if not state.terminal
    }
    documented = dict(
        (stage, (status, blocker))
        for stage, status, blocker in re.findall(
            r"^- `(\w+)`: `(\w+)`, `(\w+)`$", load_agent_policy(), re.MULTILINE
        )
    )
    assert documented, "policy.md no longer documents the stage/status/blocker table"
    assert documented == truth


def test_pause_and_resume_take_no_action_and_no_reply_channel_is_documented():
    """A control request changes state only; nothing in the policy asks for a reply."""

    policy = load_agent_policy()
    for retired in ("acknowledge_control", "visible_reply", "dashboard"):
        assert retired not in policy, retired
    assert "Neither\ntakes an Action" in policy
    for family in all_families():
        machine = machine_for(family.family_id)
        for rule in machine.transitions:
            if rule.event_kind.value in {"pause_requested", "resume_requested"}:
                assert rule.action is None, rule.rule_id
