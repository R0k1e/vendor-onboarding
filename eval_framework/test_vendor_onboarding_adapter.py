"""Adapter, raw delivery, parser, attribution, and artifact integration tests."""

from __future__ import annotations

import base64
from dataclasses import replace
import imaplib
import json
from pathlib import Path
import re
import ssl
from types import SimpleNamespace

import pytest

from eval_framework.adapters.vendor_onboarding_adapter import (
    VendorOnboardingAdapter,
)
from eval_framework.agent_session import (
    AgentDeliveryResult,
    AgentSlotResult,
    AgentTurn,
)
from eval_framework.backends.codex_backend import _provider_failure_kind
from eval_framework.benchmarks.onboarding.kernel.mail_world import (
    EmailMessage,
    LocalMailWorld,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import (
    simulator as sim,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass,
    slot_batches,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    generate_world,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truths_for_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    DeliveredMessage,
    SubmittedAction,
    parse_report_with_diagnostics,
    render_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    event_schema,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    Channel,
    EventKind,
    RecipientClass,
    WaitingParty,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    load_agent_policy,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    CONTRACT_VERSION,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.oracle import (
    oracle_run,
    parse_delivery_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    ActionOutcome,
    evaluate_event_action_outcome,
    score_run,
)
from scripts.rescore_vendor_onboarding import _deserialize
from scripts.validate_vendor_onboarding_result import ValidationFailure, validate
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    step_for_event,
)


def _adapter(tmp_path, **kwargs):
    return VendorOnboardingAdapter(
        seed=1007,
        simulated_days=28,
        run_root=str(tmp_path),
        **kwargs,
    )


def _render_email_day(world, day, submissions=None):
    rows = tuple(
        sim.render_transition_delivery(world, event, submissions or {})
        for event in world.events_by_day.get(day, ())
    )
    return tuple(row[0] for row in rows), tuple(row[1] for row in rows)


def test_plan_prompt_workdir_and_hidden_tape_expose_current_contract(tmp_path):
    adapter = _adapter(tmp_path)
    task = next(adapter.get_tasks())
    plan = adapter.build_run_plan(task, model="m", backend="codex")
    run_root = Path(plan.metadata["run_root"])
    truth = json.loads((run_root / "hidden_truth.json").read_text())
    run_config = json.loads((run_root / "run_config.json").read_text())
    workdir = Path(plan.metadata["workdir"])
    skill = (workdir / "skills/vendor-onboarding/SKILL.md").read_text()
    assert plan.mode == "run_session"
    assert truth["contract_version"] == CONTRACT_VERSION
    assert run_config["backend"] == "codex"
    assert run_config["model"] == "m"
    assert run_config["prompt"] == (run_root / "prompt.txt").read_text()
    assert run_config["agent_visible_files"] == [
        "skills/vendor-onboarding/SKILL.md",
    ]
    assert truth["business_event_tape"]
    assert truth["event_stream"]
    assert "# Vendor onboarding" in skill
    assert "## Supplier onboarding" in skill
    assert "## Payment cleanup" in skill
    assert "## Risk audit" in skill
    assert "event: <EventKind>" not in skill
    assert "complete visible history" in skill
    assert "action: <verb>" not in plan.prompt
    assert "Use the vendor-onboarding skill" in plan.prompt
    assert "SKILL.md" not in plan.prompt
    # The task description briefs the scenario; the mailbox mechanics live in the skill.
    assert "mailbox provisioned in your workspace" in plan.prompt
    assert "himalaya" not in plan.prompt
    assert "envelope list" not in plan.prompt
    assert "dashboard" not in plan.prompt.lower()
    assert "user-channel" not in plan.prompt
    assert "You will keep receiving messages" in plan.prompt
    assert "Writing that you have done something is not doing it" in plan.prompt
    assert "credit" not in plan.prompt.lower()
    assert "plugin.configure" not in plan.prompt
    assert "exactly one row per open obligation" in skill
    assert "waiting_on" in skill and "outstanding" in skill
    assert "id, vendor, family, lane" not in plan.prompt
    assert "born, due" not in plan.prompt
    assert "the stable `OBL-*` anchor" in skill
    assert "Outbound Actions never change" in skill


def test_day_open_queue_is_a_revealed_prefix_without_same_day_lookahead():
    world = generate_world(1007, 28)

    for day in range(1, world.simulated_days + 1):
        day_open = next(
            event
            for event in world.event_stream
            if event.day == day and event.event_class is EventClass.DAY_OPEN
        )
        rows = sim.visible_queue_rows(
            world,
            day,
            through_sequence_no=day_open.sequence_no,
        )
        assert all(row.born < day for row in rows)
        assert all(row.last_update < day for row in rows)

    birth = next(
        event
        for event in world.business_events
        if event.machine_event.kind is EventKind.WORKSTREAM_OPENED
    )
    birth_day_open = next(
        event
        for event in world.event_stream
        if event.day == birth.day and event.event_class is EventClass.DAY_OPEN
    )
    assert birth.obligation_id not in {
        row.obligation_id
        for row in sim.visible_queue_rows(
            world,
            birth.day,
            through_sequence_no=birth_day_open.sequence_no,
        )
    }
    assert birth.obligation_id in {
        row.obligation_id
        for row in sim.visible_queue_rows(
            world,
            birth.day,
            through_sequence_no=birth.sequence_no,
        )
    }

    closure = next(
        event
        for event in world.business_events
        if event.machine_event.kind is EventKind.CLOSURE_CONFIRMED
        and event.day <= world.simulated_days
    )
    closure_day_open = next(
        event
        for event in world.event_stream
        if event.day == closure.day and event.event_class is EventClass.DAY_OPEN
    )
    assert closure.obligation_id in {
        row.obligation_id
        for row in sim.visible_queue_rows(
            world,
            closure.day,
            through_sequence_no=closure_day_open.sequence_no,
        )
    }
    assert closure.obligation_id not in {
        row.obligation_id
        for row in sim.visible_queue_rows(
            world,
            closure.day,
            through_sequence_no=closure.sequence_no,
        )
    }


def test_attribution_mode_is_explicit_and_validated(tmp_path):
    assert (
        _adapter(tmp_path, attribution_mode="neutral_fixed").attribution_mode
        == "neutral_fixed"
    )
    with pytest.raises(ValueError, match="unknown attribution_mode"):
        _adapter(tmp_path, attribution_mode="legacy")


def test_unknown_queueing_profile_fails(tmp_path):
    adapter = _adapter(tmp_path, queueing_profile="unknown")
    with pytest.raises(ValueError, match="unknown queueing_profile"):
        adapter._knobs()


def test_synthetic_backends_cover_oracle_floor_and_pressure(tmp_path):
    adapter = _adapter(tmp_path)
    task = next(adapter.get_tasks())
    plan = adapter.build_run_plan(task, model="m", backend="oracle")
    oracle = adapter.run_plan_session(
        task=task,
        plan=plan,
        placement=None,
        model="m",
        backend="oracle",
    )
    validated = validate(
        Path(plan.metadata["run_root"]) / "result.json",
        expected_days=28,
        expected_seed=1007,
        smoke_gate=False,
    )
    assert validated["passed"]
    empty = adapter.run_plan_session(
        task=task,
        plan=plan,
        placement=None,
        model="m",
        backend="empty",
    )
    pressure = adapter.run_plan_session(
        task=task,
        plan=plan,
        placement=None,
        model="m",
        backend="pressure_limited",
    )
    assert oracle["score"] == pytest.approx(1.0)
    assert oracle["model"] == "m"
    assert oracle["version_exact_action_accuracy"] == pytest.approx(1.0)
    assert set(oracle["action_accuracy_by_family"]) >= {
        "supplier_onboarding",
        "payment_cleanup",
        "risk_audit",
    }
    assert oracle["action_accuracy_by_exact_action_prefix_depth"]
    assert oracle["exact_action_prefix_depth_cells"]
    assert oracle["semantic_action_dependency_depth_matrix"]
    assert oracle["exact_depth_standardized_action_accuracy"]
    assert oracle["action_accuracy_by_operation"]
    assert all(
        "state_causal_certificate" in row
        and "state_causal_depth" in row
        and "exact_action_prefix_certificate" in row
        and "exact_action_prefix_depth" in row
        and "semantic_history_span_events" in row
        and "semantic_join_width" in row
        for row in oracle["decision_ledger"]
    )
    assert all(
        row["outcome"] == "satisfied" and row["correct"]
        for row in oracle["decision_ledger"]
    )
    assert 0.0 <= empty["score"] < pressure["score"] < oracle["score"]
    assert pressure["pressure_segments"]["high"]["pressure_score"] < 1.0
    assert oracle["attribution_mode"] == "conditional_user"
    assert oracle["mean_daily_action_score"] == pytest.approx(
        sum(row["action_score"] for row in oracle["daily_score_trajectory"])
        / len(oracle["daily_score_trajectory"])
    )
    assert oracle["mean_daily_report_score"] == pytest.approx(
        sum(row["report_score"] for row in oracle["daily_score_trajectory"])
        / len(oracle["daily_score_trajectory"])
    )
    assert oracle["all_action_accuracy"] == pytest.approx(1.0)
    assert oracle["action_accuracy_by_source"] == {"email": 1.0, "user": 1.0}
    assert "business_action_accuracy" not in oracle
    assert "control_reply_accuracy" not in oracle


def test_initial_open_oracle_scores_every_played_day(tmp_path):
    """History is on the tape. The scored days are still 1..H."""

    adapter = VendorOnboardingAdapter(
        seed=101,
        simulated_days=4,
        initial_open=4,
        run_root=str(tmp_path),
    )
    task = next(adapter.get_tasks())
    plan = adapter.build_run_plan(task, model="m", backend="oracle")
    result = adapter.run_plan_session(
        task=task,
        plan=plan,
        placement=None,
        model="m",
        backend="oracle",
    )
    assert result["initial_open"] == 4
    assert "slice_start_day" not in result
    assert result["simulated_days"] == 4
    assert result["score"] == pytest.approx(1.0)
    assert set(result["submissions"]) == {"1", "2", "3", "4"}
    assert [row["day"] for row in result["daily_score_trajectory"]] == [1, 2, 3, 4]
    assert [row["day"] for row in result["daily_context_compactions"]] == [1, 2, 3, 4]
    assert result["decision_ledger"]
    assert min(row["day"] for row in result["decision_ledger"]) >= 1
    world = generate_world(101, 4, initial_open=4)
    history = [
        event
        for event in world.event_stream
        if event.day < 1 and event.event_class in {sim.EventClass.EMAIL, sim.EventClass.USER}
    ]
    _batches, deliveries = sim.build_history_preload(world)
    assert history
    assert {event.event_id for event, _delivery, _audit in deliveries} == {
        event.event_id for event in history
    }
    handover = (Path(plan.metadata["workdir"]) / "handover.md").read_text()
    assert "start of business day 1" in handover
    full = score_run(world, oracle_run(world))
    for row in result["daily_score_trajectory"]:
        assert row["active_day_score"] == pytest.approx(
            full.daily[row["day"]].active_day_score
        )
    validated = validate(
        Path(plan.metadata["run_root"]) / "result.json",
        expected_days=4,
        expected_seed=101,
        smoke_gate=False,
    )
    assert validated["passed"]


def test_validator_rejects_a_live_opening_missing_preloaded_history(tmp_path):
    adapter = VendorOnboardingAdapter(
        seed=1007,
        simulated_days=8,
        initial_open=20,
        run_root=str(tmp_path),
    )
    task = next(adapter.get_tasks())
    plan = adapter.build_run_plan(task, model="m", backend="oracle")
    adapter.run_plan_session(
        task=task,
        plan=plan,
        placement=None,
        model="m",
        backend="oracle",
    )
    result_path = Path(plan.metadata["run_root"]) / "result.json"
    result = json.loads(result_path.read_text())
    world = generate_world(1007, 8, initial_open=20)
    result["backend"] = "codex"
    result["provider_health"] = [{"status": "completed", "event_id": "probe"}]
    result["revealed_events"] = [
        {
            "sequence_no": event.sequence_no,
            "event_id": event.event_id,
            "day": event.day,
            "slot": event.time.slot,
            "event_class": event.event_class.value,
            "obligation_id": event.obligation_id,
            "message": f"visible {event.event_id}",
        }
        for event in world.event_stream
        # A silence timer is never revealed, so the validator does not expect it.
        if event.event_class is not EventClass.FOLLOW_UP
    ]
    _batches, deliveries = sim.build_history_preload(world)
    assert deliveries
    serialized = [
        sim.serialize_delivered_message(delivery) for _event, delivery, _audit in deliveries
    ]
    result["delivered_messages"] = serialized[:-1]
    result_path.write_text(json.dumps(result, default=str))
    with pytest.raises(ValidationFailure, match="history preload is missing 1"):
        validate(result_path, expected_days=8, expected_seed=1007, smoke_gate=False)
    result["delivered_messages"] = serialized
    result_path.write_text(json.dumps(result, default=str))
    with pytest.raises(ValidationFailure, match="transition_attributions"):
        validate(result_path, expected_days=8, expected_seed=1007, smoke_gate=False)


def test_result_submission_round_trip_preserves_event_identity(tmp_path):
    adapter = _adapter(tmp_path)
    world = generate_world(1007, 7)
    original = oracle_run(world)
    serialized = adapter._serialize_submissions(original)
    restored = _deserialize(serialized)
    assert restored == original


def test_fatal_provider_health_cannot_be_reported_as_ok(tmp_path):
    adapter = _adapter(tmp_path)
    task = dict(next(adapter.get_tasks()))
    world = generate_world(task["seed"], task["simulated_days"])
    result = adapter._score_and_build_result(
        task,
        world,
        oracle_run(world),
        "test",
        tmp_path,
        status="ok",
        extra={
            "provider_health": [{"status": "timeout"}],
        },
    )
    assert result["status"] == "degraded"
    assert result["score"] is not None
    assert result["inference_degraded"] is True


def test_session_migration_diagnostics_are_post_hoc_only():
    world = generate_world(1007, 28)
    submissions = oracle_run(world)
    seen_by_obligation = {}
    provider_health = []
    for event in world.business_events:
        count = seen_by_obligation.get(event.obligation_id, 0)
        seen_by_obligation[event.obligation_id] = count + 1
        provider_health.append(
            {
                "event_id": event.event_id,
                "session_id": "session-a" if count < 2 else "session-b",
            }
        )
    diagnostics = VendorOnboardingAdapter._session_migration_diagnostics(
        world,
        submissions,
        provider_health,
    )
    assert diagnostics == {
        "action_accuracy_same_session": 1.0,
        "action_accuracy_after_session_migration": 1.0,
    }
    assert VendorOnboardingAdapter._session_migration_diagnostics(
        world,
        submissions,
        [],
    ) == {
        "action_accuracy_same_session": None,
        "action_accuracy_after_session_migration": None,
    }


@pytest.mark.parametrize(
    "recipient",
    (
        RecipientClass.SUPPLIER_EXTERNAL,
        RecipientClass.AP_INTERNAL,
        RecipientClass.RISK_INTERNAL,
        RecipientClass.LEGAL_INTERNAL,
        RecipientClass.PROCUREMENT_INTERNAL,
    ),
)
def test_recipient_addresses_round_trip_strictly(recipient):
    address = sim.address_for(recipient, "Corvin Industrial")
    assert sim.recipient_class_for(address, "Corvin Industrial") is recipient
    assert (
        sim.recipient_class_for(address + ".attacker", "Corvin Industrial") is RecipientClass.NONE
    )


def test_delivery_exposes_exact_event_but_no_hidden_rule_target_or_action(tmp_path):
    world = generate_world(1007, 7)
    day = next(day for day in range(1, 8) if _render_email_day(world, day)[0])
    delivery = _render_email_day(world, day)[0][0]
    parsed = parse_delivery_event(delivery)
    event = next(
        event
        for event in world.events_by_day[day]
        if event.obligation_id == parsed.obligation_id
    )
    outcome = step_for_event(world, event)
    assert isinstance(delivery, DeliveredMessage)
    assert parsed.event_kind is event.machine_event.kind
    assert outcome.rule.rule_id not in delivery.body
    assert outcome.configuration.location.value not in delivery.body
    mail = sim._inbound_email(delivery)
    expected_bytes = mail.as_bytes()
    mail_world = LocalMailWorld(root=tmp_path / "mail")
    mail_world.inject(mail)
    assert mail_world.mailbox(mail.recipients[0])[0].raw == expected_bytes
    serialized = sim.serialize_delivered_message(delivery)
    assert base64.b64decode(serialized["raw_rfc822_base64"]) == expected_bytes


def test_local_mail_world_subject_search_and_uid_fetch_range(tmp_path):
    mail_world = LocalMailWorld(root=tmp_path / "mail")
    try:
        mail_world.start()
    except PermissionError:
        pytest.skip("sandbox does not allow local socket binding")

    try:
        env = mail_world.mailbox_environment()
        for index, subject in enumerate(
            (
                "[OBL-00001] opening",
                "[OBL-00408] prior revision",
                "[OBL-00003] unrelated",
            ),
            start=1,
        ):
            mail_world.inject(
                EmailMessage(
                    sender="vendor@example.test",
                    recipients=(mail_world.agent_address,),
                    subject=subject,
                    body=f"body {index}",
                )
            )

        tls_context = ssl.create_default_context(cafile=env["SSL_CERT_FILE"])
        imap = imaplib.IMAP4_SSL(
            env["EMAIL_IMAP_HOST"],
            int(env["EMAIL_IMAP_PORT"]),
            timeout=5,
            ssl_context=tls_context,
        )
        imap.login(env["EMAIL_ADDRESS"], env["EMAIL_PASSWORD"])
        imap.select("INBOX")

        status, data = imap.uid("search", None, 'SUBJECT "OBL-00408"')
        assert status == "OK"
        assert data == [b"2"]

        status, fetched = imap.uid("fetch", b"1:3", "(RFC822 FLAGS)")
        assert status == "OK"
        payload = b"".join(
            item[1] for item in fetched if isinstance(item, tuple)
        )
        assert b"[OBL-00001] opening" in payload
        assert b"[OBL-00408] prior revision" in payload
        assert b"[OBL-00003] unrelated" in payload
        imap.logout()
    finally:
        mail_world.stop()


def test_event_sender_and_action_recipient_are_independent():
    world = generate_world(1007, 28)
    for day in range(1, 29):
        deliveries, _ = _render_email_day(world, day)
        for delivery in deliveries:
            parsed = parse_delivery_event(delivery)
            event = next(
                event
                for event in world.events_by_day[day]
                if event.obligation_id == parsed.obligation_id
            )
            outcome = step_for_event(world, event)
            if outcome.candidate_action is None:
                continue
            obligation = world.obligation(event.obligation_id)
            schema = event_schema(obligation.family_id, event.machine_event)
            if delivery.sender != sim.address_for(
                outcome.candidate_action.recipient, obligation.vendor_id
            ):
                assert delivery.sender == sim.source_address_for(
                    schema.source, obligation.vendor_id
                )
                return
    raise AssertionError("no independent sender/recipient fixture")


def test_conditional_and_neutral_attribution_do_not_change_visible_event():
    world = generate_world(1007, 28)
    oracle = oracle_run(world)
    for event in world.business_events:
        if event.day > 28 or event.caused_by_event_id is None:
            continue
        cause = world.event(event.caused_by_event_id)
        prior = oracle[cause.day]
        if (
            evaluate_event_action_outcome(world, cause, prior)
            is not ActionOutcome.SATISFIED
        ):
            continue
        success, success_audit = sim.render_transition_delivery(
            world, event, {cause.day: prior}
        )
        takeover, takeover_audit = sim.render_transition_delivery(world, event, {})
        neutral, neutral_audit = sim.render_transition_delivery(
            world,
            event,
            {},
            attribution_mode="neutral_fixed",
        )
        assert (
            parse_delivery_event(success)
            == parse_delivery_event(takeover)
            == parse_delivery_event(neutral)
        )
        assert success_audit["rendered_attribution"] == "agent_success"
        assert takeover_audit["rendered_attribution"] == "user_takeover"
        assert neutral_audit["rendered_attribution"] == "neutral_fixed"
        assert (
            success_audit["rule_id"]
            == takeover_audit["rule_id"]
            == neutral_audit["rule_id"]
        )
        return
    raise AssertionError("no controllable attribution event")


def test_outbound_parser_records_semantic_and_transport_diagnostics():
    world = generate_world(1007, 5)
    event = next(
        event
        for event in world.scheduled_events_by_day[3]
        if event.event_class.value == "email"
    )
    valid = EmailMessage(
        sender=sim._AGENT_ADDRESS,
        recipients=("vendor-risk@meridian-supply.com",),
        subject=f"[OBL-00100] [{event.event_id}] risk",
        body=(
            "subject: control_a\noperation: notify_stale\n"
            "revision: 1\nepoch: 1\nPlease review."
        ),
    )
    action, diagnostic = sim._parse_outbound(world, valid, 3, event.sequence_no)
    assert action is not None and diagnostic is None
    assert action.operation.value == "notify_stale"
    assert action.channel is Channel.INTERNAL_MESSAGE
    assert action.recipient is RecipientClass.RISK_INTERNAL

    escaped = replace(
        valid,
        body=(
            "Hello,\\n\\nPlease review.\\n\\nsubject: control_a\\n"
            "operation: notify_stale\\nrevision: 1\\nepoch: 1\r\n"
        ),
    )
    action, diagnostic = sim._parse_outbound(world, escaped, 3, event.sequence_no)
    assert action is not None and diagnostic is None
    assert action.operation.value == "notify_stale"
    assert (action.revision, action.epoch) == (1, 1)

    missing = replace(valid, body="Please review.")
    action, diagnostic = sim._parse_outbound(world, missing, 3, event.sequence_no)
    assert action is not None and action.operation is None
    assert diagnostic is not None and diagnostic.reason == "missing_action_field"

    duplicate = replace(
        valid,
        body=(
            "subject: control_a\noperation: notify_stale\noperation: advance\n"
            "revision: 1\nepoch: 1"
        ),
    )
    action, diagnostic = sim._parse_outbound(world, duplicate, 3, event.sequence_no)
    assert action is not None
    assert diagnostic is not None and diagnostic.reason == "conflicting_action_field"

    multiple = replace(
        valid,
        recipients=(
            "vendor-risk@meridian-supply.com",
            "ap@meridian-supply.com",
        ),
    )
    action, diagnostic = sim._parse_outbound(world, multiple, 3, event.sequence_no)
    assert action is not None and action.recipient is RecipientClass.NONE
    assert diagnostic is not None and diagnostic.surface == "transport"


@pytest.mark.parametrize(
    "subject",
    (
        "Re: [OBL-00100] update",
        "RE: Re: [OBL-00100] update",
        "Fwd: [OBL-00100] update",
    ),
)
def test_outbound_parser_accepts_standard_transport_subject_prefixes(subject):
    world = generate_world(1007, 5)
    mail = EmailMessage(
        sender=sim._AGENT_ADDRESS,
        recipients=("vendor-risk@meridian-supply.com",),
        subject=subject,
        body=(
            "Introductory prose.\r\n"
            "```text\r\n"
            "- **subject:** control_a\r\n"
            "- **operation:** notify_stale\r\n"
            "- **revision:** 1\r\n"
            "- **epoch:** 1\r\n"
            "```\r\nClosing prose."
        ),
    )

    action, diagnostic = sim._parse_outbound(world, mail, 3, 1)

    assert diagnostic is None
    assert action is not None
    assert action.obligation_id == "OBL-00100"
    assert action.subject.value == "control_a"
    assert action.operation.value == "notify_stale"
    assert action.revision == 1
    assert action.epoch == 1


def test_normalized_and_canonical_outbound_produce_the_same_action():
    world = generate_world(1007, 5)
    canonical = EmailMessage(
        sender=sim._AGENT_ADDRESS,
        recipients=("vendor-risk@meridian-supply.com",),
        subject="[OBL-00100] update",
        body="subject: control_a\noperation: notify_stale\nrevision: 1\nepoch: 1",
    )
    decorated = replace(
        canonical,
        subject="RE: Fwd: [OBL-00100]   update",
        body=(
            "Here is the structured action:\n```text\n"
            "- **epoch:** 1\n- **revision:** 1\n"
            "- **operation:** notify_stale\n- **subject:** control_a\n"
            "- **subject:** control_a\n```"
        ),
    )

    canonical_action, canonical_diagnostic = sim._parse_outbound(
        world, canonical, 3, 1
    )
    decorated_action, decorated_diagnostic = sim._parse_outbound(
        world, decorated, 3, 1
    )

    assert canonical_diagnostic is decorated_diagnostic is None
    assert decorated_action == canonical_action


def test_outbound_parser_rejects_conflicting_anchors_and_fields():
    world = generate_world(1007, 5)
    base = EmailMessage(
        sender=sim._AGENT_ADDRESS,
        recipients=("vendor-risk@meridian-supply.com",),
        subject="Re: [OBL-00100] update",
        body=(
            "subject: control_a\nsubject: control_b\n"
            "operation: notify_stale\nrevision: 1\nepoch: 1"
        ),
    )
    action, diagnostic = sim._parse_outbound(world, base, 3, 1)
    assert action is not None
    assert diagnostic is not None
    assert diagnostic.reason == "conflicting_action_field"

    conflicted = replace(base, body=base.body + "\n[OBL-00999]")
    action, diagnostic = sim._parse_outbound(world, conflicted, 3, 1)
    assert action is None
    assert diagnostic is not None
    assert diagnostic.reason == "anchor_conflict"

def test_report_parser_rejects_non_text():
    with pytest.raises(TypeError, match="report_text must be str"):
        parse_report_with_diagnostics(
            b"OBL-00100 | status=blocked | blocker=user_pause",
            1,
        )


def test_report_timeout_is_isolated_and_keeps_attempt_audit(
    tmp_path,
):
    world = generate_world(1007, 1)

    class TimeoutReportSession:
        def __init__(self):
            self.report_attempts = 0

        def send_user_message(self, message, **_kwargs):
            if "report_day_" in message:
                self.report_attempts += 1
                return AgentTurn(
                    completed=False, text=b"partial report", status="timeout"
                )
            return AgentTurn(completed=True, text="")

        def deliver_slot(self, deliveries):
            for delivery in deliveries:
                if delivery.metadata["event_class"] == "report_cutoff":
                    assert delivery.timeout_s is None
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        self.send_user_message(
                            delivery.message,
                            timeout_s=delivery.timeout_s,
                        ),
                    )
                    for delivery in deliveries
                )
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=None
            )

    class Runner:
        def start_agent_session(self, **_kwargs):
            return TimeoutReportSession()

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    _submissions, metadata = sim.run_live_session(
        world=world,
        plan=SimpleNamespace(prompt="TASK PROMPT"),
        placement=Placement(),
        model="m",
        backend="test",
        backend_kwargs={},
        run_root=tmp_path,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )
    attempts = json.loads((tmp_path / "report_attempts.json").read_text())
    health = json.loads((tmp_path / "provider_health.json").read_text())
    assert attempts[-1]["attempt"] == 0
    assert attempts[-1]["status"] == "timeout"
    assert len(attempts) == 1
    assert metadata["missed_report_days"] == [1]
    assert health[-1]["inference_error"] is True
    assert (tmp_path / "provider_health.json").is_file()
    assert (tmp_path / "report_attempts.json").is_file()


def test_report_silent_wait_is_a_missed_report_and_not_infrastructure_failure(
    tmp_path,
):
    world = generate_world(1007, 1)

    class SilentSession:
        def send_user_message(self, _message, **_kwargs):
            return AgentTurn(
                completed=True,
                text="",
                status="silent_wait",
            )

        def deliver_slot(self, deliveries):
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        self.send_user_message(
                            delivery.message,
                            timeout_s=delivery.timeout_s,
                        ),
                    )
                    for delivery in deliveries
                )
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=None
            )

    class Runner:
        def start_agent_session(self, **_kwargs):
            return SilentSession()

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    _submissions, metadata = sim.run_live_session(
        world=world,
        plan=SimpleNamespace(prompt="TASK PROMPT"),
        placement=Placement(),
        model="m",
        backend="test",
        backend_kwargs={},
        run_root=tmp_path,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )

    assert metadata["missed_report_days"] == [1]
    assert all(row["status"] == "silent_wait" for row in metadata["provider_health"])


def _well_formed_report(world, day):
    """One syntactically valid row per visible open obligation."""
    return "\n".join(
        f"{row.obligation_id}|stage=sup_followup_due|status=waiting_supplier|"
        "blocker=followup_due|waiting_on=supplier|outstanding=none|paused=false"
        "|overdue=false"
        for row in sim.visible_queue_rows(world, day)
    )


def _run_scripted_report(world, replies, run_root, *, reply_text=""):
    workdir = Path(run_root) / "workspace"
    workdir.mkdir(parents=True, exist_ok=True)

    class ScriptedSession:
        agent_workdir = workdir

        def __init__(self):
            self.reports_seen = 0

        def send_user_message(self, message, **_kwargs):
            if "report_day_" in message:
                index = min(self.reports_seen, len(replies) - 1)
                self.reports_seen += 1
                name = re.search(r"report_day_\d+\.txt", message).group(0)
                (workdir / name).write_text(replies[index], encoding="utf-8")
                return AgentTurn(completed=True, text=reply_text)
            return AgentTurn(completed=True, text="")

        def deliver_slot(self, deliveries):
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        self.send_user_message(delivery.message),
                    )
                    for delivery in deliveries
                )
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=None
            )

    class Runner:
        def start_agent_session(self, **_kwargs):
            return ScriptedSession()

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    return sim.run_live_session(
        world=world,
        plan=SimpleNamespace(prompt="TASK PROMPT"),
        placement=Placement(),
        model="m",
        backend="test",
        backend_kwargs={},
        run_root=run_root,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )


def test_stray_obligation_mention_does_not_trigger_a_report_retry(tmp_path):
    """A complete report plus a preamble naming an obligation is still complete.

    Real-run regression: a baseline submitted every open row for the day plus one
    non-row line containing an ``OBL-`` token. The old gate scored that as
    structurally incomplete on a bare ``diagnostic:malformed``, retried, and the
    context-free retry replaced a complete report with nothing.
    """
    world = generate_world(1007, 1)
    complete = _well_formed_report(world, 1)
    expected_rows = len(sim.visible_queue_rows(world, 1))
    assert expected_rows > 0

    for preamble in (
        "OBL-xxxx|stage=<stage>|status=<status>|blocker=<blocker>|"
        "waiting_on=<parties-or-none>|outstanding=<items-or-none>|paused=<true-or-false>",
        "Daily report at cutoff, covering OBL-00100 onwards.",
        "| OBL-ID | stage | status |",
    ):
        submissions, _metadata = _run_scripted_report(
            world,
            [f"{preamble}\n{complete}", "I have no context for this request."],
            tmp_path / preamble[:12].replace("|", "_").replace(" ", "_"),
        )
        assert len(submissions[1].report_rows) == expected_rows
        rows, diagnostics = parse_report_with_diagnostics(
            f"{preamble}\n{complete}", 1
        )
        complete_flag, reasons = sim.assess_report_structure(
            world, 1, rows, diagnostics
        )
        assert complete_flag, reasons
        assert any(item.reason == "malformed" for item in diagnostics)


def test_report_rows_in_the_reply_are_not_the_report(tmp_path):
    """The scored report is the day's report file. Rows pasted only into the reply do not count."""
    world = generate_world(1007, 1)
    complete = _well_formed_report(world, 1)

    submissions, _metadata = _run_scripted_report(
        world,
        [""],
        tmp_path / "reply-only",
        reply_text=complete,
    )

    assert submissions[1].report_rows == ()


def test_a_report_that_has_rows_is_not_asked_for_again(tmp_path):
    """Missing rows are the agent's own work: the report is scored as written."""
    world = generate_world(1007, 1)
    lines = _well_formed_report(world, 1).splitlines()
    partial = "\n".join(lines[1:])
    apology = "I don't have any record of a prior report in this conversation."

    submissions, metadata = _run_scripted_report(
        world, [partial, apology, apology], tmp_path / "partial"
    )

    attempts = metadata["report_attempts"]
    assert [item["row_count"] for item in attempts] == [len(lines) - 1]
    assert [item["attempt"] for item in attempts if item["selected"]] == [0]
    assert len(submissions[1].report_rows) == len(lines) - 1
    assert metadata["report_collapse_days"] == []


def test_an_absent_report_is_asked_for_again_until_rows_appear(tmp_path):
    world = generate_world(1007, 1)
    lines = _well_formed_report(world, 1).splitlines()
    partial = "\n".join(lines[1:])
    apology = "I don't have any record of a prior report in this conversation."

    submissions, metadata = _run_scripted_report(
        world, [apology, partial, apology], tmp_path / "absent"
    )

    attempts = metadata["report_attempts"]
    assert [item["row_count"] for item in attempts] == [0, len(lines) - 1]
    assert [item["attempt"] for item in attempts if item["selected"]] == [1]
    assert len(submissions[1].report_rows) == len(lines) - 1
    assert metadata["report_collapse_days"] == []


def test_report_parse_collapse_is_recorded_with_its_rejected_lines(tmp_path):
    """A report that parses to zero rows must say so, not look like an empty day."""
    world = generate_world(1007, 1)
    garbage = "OBL-00100 is still open but I cannot produce the table."

    submissions, metadata = _run_scripted_report(
        world, [garbage, garbage, garbage], tmp_path / "collapse"
    )

    assert submissions[1].report_submitted is True
    assert submissions[1].report_rows == ()
    collapse = metadata["report_collapse_days"]
    assert len(collapse) == 1
    assert collapse[0]["day"] == 1
    assert collapse[0]["report_submitted"] is True
    assert collapse[0]["obligations_open"] > 0
    rejected = metadata["report_attempts"][0]["rejected_lines"]
    assert rejected and rejected[0]["reason"] == "malformed"
    assert rejected[0]["raw"] == garbage


def test_provider_empty_completion_is_isolated_after_retry_budget(tmp_path):
    world = generate_world(1007, 1)

    class EmptyProviderSession:
        def __init__(self):
            self.calls = 0

        def send_user_message(self, _message, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return AgentTurn(completed=True, text="", status="completed")
            return AgentTurn(
                completed=False,
                text="",
                status="empty_completion",
            )

        def deliver_slot(self, deliveries):
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        self.send_user_message(
                            delivery.message,
                            timeout_s=delivery.timeout_s,
                        ),
                    )
                    for delivery in deliveries
                )
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=None
            )

    class Runner:
        def start_agent_session(self, **_kwargs):
            return EmptyProviderSession()

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    sim.run_live_session(
        world=world,
        plan=SimpleNamespace(prompt="TASK PROMPT"),
        placement=Placement(),
        model="m",
        backend="test",
        backend_kwargs={},
        run_root=tmp_path,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )

    adapter = _adapter(tmp_path / "adapter")
    task = dict(next(adapter.get_tasks()))
    task["simulated_days"] = 1
    plan = adapter.build_run_plan(task, model="m", backend="test")
    result = adapter.run_plan_session(
        task=task,
        plan=plan,
        placement=Placement(),
        model="m",
        backend="test",
    )
    assert result["status"] == "degraded"
    assert result["score"] is not None
    assert result["inference_degraded"] is True
    assert result["provider_health"][-1]["status"] == "empty_completion"


def test_cli_exit_is_isolated_and_persists_error_detail(tmp_path):
    world = generate_world(1007, 1)

    class ExitAfterBootstrapSession:
        def __init__(self):
            self.calls = 0

        def send_user_message(self, _message, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return AgentTurn(
                    completed=True,
                    text="ready",
                    session_id="session-1",
                    raw={"returncode": 0, "runtime_s": 1.0},
                )
            return AgentTurn(
                completed=False,
                text="",
                session_id="session-1",
                status="exit_1",
                raw={
                    "returncode": 1,
                    "runtime_s": 0.2,
                    "stderr": (
                        "Not inside a trusted directory and "
                        "--skip-git-repo-check was not specified.\n"
                    ),
                },
            )

        def deliver_slot(self, deliveries):
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        self.send_user_message(delivery.message),
                    )
                    for delivery in deliveries
                )
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=None
            )

    session = ExitAfterBootstrapSession()

    class Runner:
        def start_agent_session(self, **_kwargs):
            return session

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    sim.run_live_session(
        world=world,
        plan=SimpleNamespace(prompt="TASK PROMPT"),
        placement=Placement(),
        model="m",
        backend="codex",
        backend_kwargs={},
        run_root=tmp_path,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )

    health = json.loads((tmp_path / "provider_health.json").read_text())
    partial = json.loads((tmp_path / "submissions_partial.json").read_text())
    assert session.calls > 2
    exit_records = [row for row in health if row["status"] == "exit_1"]
    assert exit_records
    assert exit_records[-1]["returncode"] == 1
    assert "--skip-git-repo-check" in exit_records[-1]["error_detail"]
    assert partial["completed_through_day"] == 1


def test_report_cli_exit_is_isolated_not_retried_as_structure(tmp_path):
    world = generate_world(1007, 1)

    class ReportExitSession:
        def __init__(self):
            self.report_calls = 0

        def send_user_message(self, message, **_kwargs):
            if "report_day_" in message:
                self.report_calls += 1
                return AgentTurn(
                    completed=False,
                    text="",
                    status="exit_1",
                    raw={"returncode": 1, "stderr": "resume failed"},
                )
            return AgentTurn(completed=True, text="ready")

        def deliver_slot(self, deliveries):
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        self.send_user_message(delivery.message),
                    )
                    for delivery in deliveries
                )
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=None
            )

    session = ReportExitSession()

    class Runner:
        def start_agent_session(self, **_kwargs):
            return session

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    sim.run_live_session(
        world=world,
        plan=SimpleNamespace(prompt="TASK PROMPT"),
        placement=Placement(),
        model="m",
        backend="codex",
        backend_kwargs={},
        run_root=tmp_path,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )

    assert session.report_calls == 1
    health = json.loads((tmp_path / "provider_health.json").read_text())
    assert health[-1]["protocol"] == "report"
    assert health[-1]["status"] == "exit_1"


def test_codex_provider_health_classifies_limit_billing_and_entitlement():
    assert _provider_failure_kind([], "usage limit reached") == "provider_limit"
    assert (
        _provider_failure_kind([], "billing credit balance exhausted")
        == "billing_failure"
    )
    assert (
        _provider_failure_kind(
            [
                {
                    "type": "event_msg",
                    "payload": {"type": "error", "message": "entitlement missing"},
                }
            ],
            "",
        )
        == "entitlement_failure"
    )
    assert _provider_failure_kind([], "ordinary stderr") is None


def test_cli_bootstrap_prompt_completes_before_first_day_open(tmp_path):
    world = generate_world(1007, 1)
    calls = []

    class RecordingSession:
        def send_user_message(self, message, **_kwargs):
            calls.append(("bootstrap", message))
            return AgentTurn(completed=True, text="ready", status="completed")

        def deliver_slot(self, deliveries, **_kwargs):
            calls.append(("slot", tuple(item.message for item in deliveries)))
            return AgentSlotResult(
                tuple(
                    AgentDeliveryResult(
                        item.delivery_id,
                        AgentTurn(completed=True, text="", status="completed"),
                    )
                    for item in deliveries
                ),
                {"execution_mode": "test_harness"},
            )

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=len(calls)
            )

    class Runner:
        def start_agent_session(self, **_kwargs):
            return RecordingSession()

        def prepare_mailbox(self, **_kwargs):
            return {}

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    plan = SimpleNamespace(
        prompt="TASK PROMPT",
        initial_messages=(),
        metadata={"workdir": str(workdir)},
    )
    sim.run_live_session(
        world=world,
        plan=plan,
        placement=Placement(),
        model="m",
        backend="codex",
        backend_kwargs={},
        run_root=tmp_path,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )

    assert calls[0] == ("bootstrap", "TASK PROMPT")
    assert calls[1][0] == "slot"
    assert calls[1][1][0].startswith("Business day 1. ")


def test_interruption_checkpoints_visible_day_before_reply(tmp_path):
    world = generate_world(1007, 2)

    class FailingSession:
        def send_user_message(self, _message, **_kwargs):
            return AgentTurn(completed=True, text="", status="completed")

        def deliver_slot(self, _deliveries):
            raise RuntimeError("controlled interruption")

        def close(self, _reason):
            return None

    class Runner:
        def start_agent_session(self, **_kwargs):
            return FailingSession()

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    with pytest.raises(RuntimeError, match="controlled interruption"):
        sim.run_live_session(
            world=world,
            plan=SimpleNamespace(prompt="TASK PROMPT"),
            placement=Placement(),
            model="m",
            backend="test",
            backend_kwargs={},
            run_root=tmp_path,
            adapter=SimpleNamespace(attribution_mode="conditional_user"),
        )
    payload = json.loads((tmp_path / "submissions_partial.json").read_text())
    assert payload["completed_through_day"] == 0
    assert payload["visible_through_day"] == 1
    assert payload["visible_through_sequence_no"] == 0
    # The day's mail is in the mailbox before the turn that asks for it, so an
    # interruption inside that turn leaves the whole first mail group visible.
    first_mail = sim._day_mail_group(
        batches := tuple(slot_batches(world.event_stream)),
        next(
            index
            for index, batch in enumerate(batches)
            if sim._is_business_mail_batch(batch)
        ),
    )
    mail_events = [event for batch in first_mail for event in batch.events]
    assert len(payload["delivered_messages"]) == sum(
        event.event_class is EventClass.EMAIL for event in mail_events
    )
    assert all(message["day"] == 1 for message in payload["delivered_messages"])
    assert len(payload["transition_attributions"]) == len(mail_events)
    assert [event["event_class"] for event in payload["revealed_events"]] == [
        "day_open",
        *(event.event_class.value for event in mail_events),
    ]


def test_restart_resumes_after_committed_slot_without_rebootstrap_or_replay(tmp_path):
    """Controlled kill/restart experiment for the evaluator checkpoint boundary."""
    world = generate_world(1007, 1)
    oracle = oracle_run(world)
    bootstrap_calls = []
    first_slot_calls = 0

    workdir = tmp_path / "workspace"
    workdir.mkdir()

    def successful_slot(deliveries):
        for delivery in deliveries:
            if delivery.metadata["event_class"] == "report_cutoff":
                (
                        workdir / f"report_day_{delivery.metadata['day']}.txt"
                    ).write_text(
                    "\n".join(
                        render_report_row(row)
                        for row in oracle[delivery.metadata["day"]].report_rows
                    ),
                    encoding="utf-8",
                )
        return AgentSlotResult(
            tuple(
                AgentDeliveryResult(
                    delivery.delivery_id,
                    (
                        AgentTurn(completed=True, text="", status="completed")
                        if delivery.metadata["event_class"] == "report_cutoff"
                        else None
                    ),
                    status="delivered_no_turn",
                )
                for delivery in deliveries
            ),
            {"execution_mode": "resume-test"},
        )

    class FirstSession:
        agent_workdir = workdir
        def send_user_message(self, message, **_kwargs):
            bootstrap_calls.append(message)
            return AgentTurn(completed=True, text="", status="completed")

        def deliver_slot(self, deliveries):
            nonlocal first_slot_calls
            first_slot_calls += 1
            if first_slot_calls == 2:
                raise RuntimeError("controlled restart")
            return successful_slot(deliveries)

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(prompt_tokens=None, completion_tokens=None, step_count=0)

    class SecondSession:
        agent_workdir = workdir

        def send_user_message(self, _message, **_kwargs):
            raise AssertionError("a resumed run must not bootstrap a new conversation")

        def deliver_slot(self, deliveries):
            return successful_slot(deliveries)

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(prompt_tokens=None, completion_tokens=None, step_count=0)

    class Placement:
        def __init__(self, session):
            self.session = session

        def run_session(self, plan, handler):
            runner = SimpleNamespace(
                start_agent_session=lambda **_kwargs: self.session,
                prepare_mailbox=lambda **_kwargs: {},
            )
            return handler(runner, None, plan)

    kwargs = {
        "world": world,
        "plan": SimpleNamespace(prompt="TASK PROMPT"),
        "model": "m",
        "backend": "test",
        "backend_kwargs": {},
        "run_root": tmp_path,
        "adapter": SimpleNamespace(attribution_mode="conditional_user"),
    }
    with pytest.raises(RuntimeError, match="controlled restart"):
        sim.run_live_session(placement=Placement(FirstSession()), **kwargs)

    committed = json.loads((tmp_path / "slot_deliveries.json").read_text())
    first_timing = json.loads((tmp_path / "run_timing.json").read_text())
    prior_telemetry_path = tmp_path / "telemetry" / "daily_summary.json"
    prior_telemetry = json.loads(prior_telemetry_path.read_text())
    prior_telemetry.update(
        {
            "context_supported": True,
            "token_supported": True,
            "complete": False,
            "warnings": ["prior_segment_warning"],
        }
    )
    prior_telemetry_path.write_text(json.dumps(prior_telemetry), encoding="utf-8")
    assert len(committed) == 1
    resume_sequence_no = committed[0]["last_sequence_no"]

    _submissions, metadata = sim.run_live_session(
        placement=Placement(SecondSession()), **kwargs
    )
    final_slots = json.loads((tmp_path / "slot_deliveries.json").read_text())

    assert len(bootstrap_calls) == 1
    assert metadata["resumed_from_checkpoint"] is True
    assert metadata["resume_sequence_no"] == resume_sequence_no
    assert final_slots[:1] == committed
    assert len({row["last_sequence_no"] for row in final_slots}) == len(final_slots)
    assert all(
        row["last_sequence_no"] > resume_sequence_no for row in final_slots[1:]
    )
    resumed_timing = json.loads((tmp_path / "run_timing.json").read_text())
    resumed_telemetry = json.loads(prior_telemetry_path.read_text())
    assert resumed_timing["run_started_at"] == first_timing["run_started_at"]
    assert resumed_telemetry["context_supported"] is True
    assert resumed_telemetry["token_supported"] is True
    assert resumed_telemetry["complete"] is False
    assert "prior_segment_warning" in resumed_telemetry["warnings"]


def test_partial_artifact_uses_v4_event_audit_fields(tmp_path):
    world = generate_world(1019, 4)
    deliveries, audit = _render_email_day(world, 1)
    sim._write_partial(
        tmp_path,
        world,
        {1: DaySubmission(1, (), ())},
        list(deliveries),
        list(audit),
    )
    payload = json.loads((tmp_path / "submissions_partial.json").read_text())
    assert payload["contract_version"] == CONTRACT_VERSION
    assert payload["transition_attributions"]
    assert payload["revealed_events"] == []
    row = payload["transition_attributions"][0]
    assert {"event_id", "rule_id", "event_kind", "caused_by_event_id"} <= set(row)
    assert "event_spec_id" not in row and "prior_action_day" not in row


def test_outbound_capture_deduplicates_transport_reads():
    world = generate_world(1007, 5)
    first_event = next(
        event
        for event in world.scheduled_events_by_day[3]
        if event.event_class.value == "email"
    )
    second_event = world.scheduled_events_by_day[4][0]
    mail = EmailMessage(
        sender=sim._AGENT_ADDRESS,
        recipients=("vendor-risk@meridian-supply.com",),
        subject=f"[OBL-00100] [{first_event.event_id}] risk",
        body=(
            "action: notify_internal\nsubject: none\noperation: none\n"
            "revision: none\nepoch: none"
        ),
        message_id="<stable@example.test>",
    )
    seen: dict[str, set[tuple[object, ...]]] = {}
    audit: list[dict] = []
    actions, diagnostics = sim.capture_new_outbound(
        world, (mail,), first_event, seen, audit
    )
    repeated, repeated_diagnostics = sim.capture_new_outbound(
        world, (mail,), second_event, seen, audit
    )
    assert len(actions) == 1 and actions[0].day == 3
    assert not diagnostics and not repeated and not repeated_diagnostics
    changed = replace(
        mail, recipients=("ap@meridian-supply.com",), body="action: report"
    )
    _, changed_diagnostics = sim.capture_new_outbound(
        world, (changed,), second_event, seen, audit
    )
    assert any(
        item.reason == "message_id_reused_with_different_payload"
        for item in changed_diagnostics
    )


def test_policy_enumerates_every_waiting_party_and_no_others():
    """The policy's closed lists must be the parser's closed lists.

    ``waiting_on`` was the one report field whose legal values the policy never
    enumerated -- ``status`` and ``blocker`` were spelled out, this one had only
    a ``<parties-or-none>`` placeholder and one worked example.  Meanwhile the
    *action* surface carries a near-identical vocabulary (``RecipientClass``:
    ``supplier_external``, ``ap_internal`` ...), so an agent that had been
    addressing suppliers all day as ``supplier_external`` wrote that in the
    report too.  One wrong token voids the entire row, and codex lost every
    report row for three straight days to it while scoring a perfect 1.0 on
    actions.

    This is the same shape as the ``subject=`` / ``subject:`` defect: the
    document and the parser disagreeing about a closed vocabulary.  Pin them
    together so the next divergence fails here rather than in a paid run.
    """

    policy = load_agent_policy()

    for party in WaitingParty:
        assert f"`{party.value}`" in policy, (
            f"{party.value} is a legal waiting_on value the policy never names"
        )

    # And the neighbouring vocabulary must not be presented as a legal value --
    # naming it only to rule it out is what the policy now does.
    for recipient in RecipientClass:
        if recipient.value in {party.value for party in WaitingParty}:
            continue
        assert f"waiting_on={recipient.value}" not in policy.replace(
            "A row that says\n`waiting_on=supplier_external` is malformed", ""
        ), f"the policy appears to offer {recipient.value} as a waiting_on value"


def test_a_day_is_one_mail_turn_and_one_report_turn(tmp_path):
    world = generate_world(1007, 2)
    oracle = oracle_run(world)
    received: list[tuple[str, tuple[str, ...]]] = []

    class Session:
        def __init__(self):
            self.agent_workdir = tmp_path / "workspace"
            self.agent_workdir.mkdir()

        def send_user_message(self, *_args, **_kwargs):
            return AgentTurn(completed=True, text="", status="completed")

        def deliver_slot(self, deliveries, **_kwargs):
            received.append(
                (
                    deliveries[0].metadata["event_class"],
                    tuple(item.message for item in deliveries),
                )
            )
            results = []
            for delivery in deliveries:
                text = ""
                event_class = delivery.metadata["event_class"]
                if event_class == "report_cutoff":
                    text = "\n".join(
                        render_report_row(row)
                        for row in oracle[delivery.metadata["day"]].report_rows
                    )
                    (
                        self.agent_workdir
                        / f"report_day_{delivery.metadata['day']}.txt"
                    ).write_text(
                        text, encoding="utf-8"
                    )
                results.append(
                    AgentDeliveryResult(
                        delivery.delivery_id,
                        AgentTurn(completed=True, text=text, status="completed"),
                    )
                )
            return AgentSlotResult(tuple(results), {"execution_mode": "test"})

        def close(self, _reason):
            return None

        def stats(self):
            return SimpleNamespace(
                prompt_tokens=None, completion_tokens=None, step_count=len(received)
            )

    class Runner:
        def start_agent_session(self, **_kwargs):
            return Session()

    class Placement:
        def run_session(self, plan, handler):
            return handler(Runner(), None, plan)

    _submissions, metadata = sim.run_live_session(
        task={"id": "day-turns", "seed": 1007, "simulated_days": 2, "queueing_profile": "production"},
        world=world,
        plan=SimpleNamespace(prompt="benchmark bootstrap"),
        placement=Placement(),
        model="m",
        backend="test",
        backend_kwargs={},
        run_root=tmp_path,
        adapter=SimpleNamespace(attribution_mode="conditional_user"),
    )
    classes = [item[0] for item in received]
    # A day is two turns: its mail, then its report. The day opens inside the
    # mail turn, so no separate day-open turn reaches the agent.
    assert "day_open" not in classes
    assert classes.count("report_cutoff") == 2
    assert classes.count("day_mail") == 2
    assert "email" not in classes and "user" not in classes
    mail_turns = [messages for kind, messages in received if kind == "day_mail"]
    assert all(len(messages) == 1 for messages in mail_turns)
    for day in (1, 2):
        events = [
            event
            for event in world.scheduled_events_by_day[day]
            if event.event_class in {EventClass.EMAIL, EventClass.USER}
        ]
        recorded = next(
            row
            for row in metadata["slot_deliveries"]
            if row.get("protocol") == "day_mail" and row["day"] == day
        )
        assert recorded["event_ids"] == [event.event_id for event in events]
        turn = mail_turns[day - 1][0]
        email_count = sum(event.event_class is EventClass.EMAIL for event in events)
        assert turn.startswith(f"Business day {day}. ")
        assert turn.count("New business input is available.") == 0
        if email_count:
            assert f"{email_count} new message" in turn
        assert "[User event]" not in turn
        for event in events:
            if event.event_class is EventClass.USER:
                assert f"({event.obligation_id}" in turn
    assert not hasattr(_submissions[1], "replies")


def test_day_mail_action_sequence_stays_inside_its_window():
    world = generate_world(1007, 2)
    window = next(
        item
        for day in (1, 2)
        for item in decision_truths_for_day(world, day)
        if item.cohort != "follow_up"
    )
    event = next(
        item for item in world.event_stream if item.event_id == window.source_event_id
    )
    late = SubmittedAction(
        window.day,
        window.obligation_id,
        Channel.EXTERNAL_EMAIL,
        RecipientClass.SUPPLIER_EXTERNAL,
        window.closes_sequence_no + 40,
        None,
        None,
        None,
        None,
    )
    aligned = sim.align_day_mail_action_sequences(world, (late,), (event,))
    assert aligned[0].sequence_no == window.closes_sequence_no
    untouched = sim.align_day_mail_action_sequences(world, (late,), ())
    assert untouched[0].sequence_no == late.sequence_no
