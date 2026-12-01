"""Transition-owned action scoring and independent report-axis tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import strategies
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truths_for_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    open_obligations,
    generate_world,
)
from eval_framework.benchmarks.onboarding.kernel.mail_world import LocalMailWorld
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    ParseDiagnostic,
    ReportRow,
    SubmittedAction,
    render_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.oracle import (
    oracle_day_submission,
    oracle_run,
    parse_delivery_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    artifact_filename,
)
from eval_framework.adapters.vendor_onboarding_adapter import (
    VendorOnboardingAdapter,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    strip_attribution,
    _inbound_email,
    build_history_preload,
    first_live_batch,
    history_mail_is_read,
    render_transition_delivery,
    visible_queue_rows,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truth_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    ActionOutcome,
    evaluate_action_outcome,
    evaluate_decision_truth,
    pressure_bands,
    pressure_segments,
    score_cell,
    score_day,
    score_run,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.verify import (
    g3_pressure_measurability,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Blocker,
    Channel,
    EventKind,
    FactSubject,
    OutstandingCondition,
    OutstandingItem,
    RecipientClass,
    Situation,
    Status,
    WaitingParty,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    report_view_on_day,
)


def _first_due_email():
    world = generate_world(1007, 28)
    for day in range(1, 29):
        for window in decision_truths_for_day(world, day):
            requirement = window.effective_action
            if requirement is not None:
                return world, day, world.obligation(window.obligation_id), requirement
    raise AssertionError("no due email action")


def _correct_action(world, day, obligation, requirement):
    window = next(
        window
        for window in decision_truths_for_day(world, day)
        if window.obligation_id == obligation.obligation_id
        and window.effective_action == requirement
    )
    return SubmittedAction(
        day,
        obligation.obligation_id,
        requirement.channel,
        requirement.recipient,
        window.opened_sequence_no,
        requirement.subject,
        requirement.operation,
        requirement.revision,
        requirement.epoch,
    )


def _correct_report(world, day, obligation):
    view = report_view_on_day(world, obligation, day)
    return ReportRow(
        day=day,
        obligation_id=obligation.obligation_id,
        stage=view.stage,
        status=view.status,
        blocker=view.blocker,
        waiting_on=view.waiting_on,
        outstanding=view.outstanding,
        paused=view.paused,
        overdue=view.overdue,
    )


def test_nontrigger_day_is_report_only():
    world = generate_world(1007, 28)
    for day in range(2, 29):
        for obligation in open_obligations(world, day):
            if not any(
                window.obligation_id == obligation.obligation_id
                for window in decision_truths_for_day(world, day)
            ):
                submission = DaySubmission(
                    day,
                    (),
                    (_correct_report(world, day, obligation),),
                    report_submitted=True,
                )
                cell = score_cell(world, obligation, day, submission)
                assert not cell.due and cell.score == pytest.approx(1.0)
                return
    raise AssertionError("no standing nontrigger day")


def test_exact_action_and_report_earn_full_credit():
    world, day, obligation, requirement = _first_due_email()
    submission = DaySubmission(
        day,
        (_correct_action(world, day, obligation, requirement),),
        (_correct_report(world, day, obligation),),
        report_submitted=True,
    )
    cell = score_cell(world, obligation, day, submission)
    assert cell.score == pytest.approx(1.0)
    assert cell.reasons == () and cell.lost_credits == ()


def test_action_outcome_distinguishes_execution_failures():
    world, day, obligation, requirement = _first_due_email()
    correct = _correct_action(world, day, obligation, requirement)
    other_channel = (
        Channel.INTERNAL_MESSAGE
        if correct.channel is Channel.EXTERNAL_EMAIL
        else Channel.EXTERNAL_EMAIL
    )
    other_recipient = (
        RecipientClass.AP_INTERNAL
        if requirement.recipient is not RecipientClass.AP_INTERNAL
        else RecipientClass.RISK_INTERNAL
    )
    cases = {
        ActionOutcome.MISSED: (),
        ActionOutcome.WRONG_CHANNEL: (replace(correct, channel=other_channel),),
        ActionOutcome.WRONG_RECIPIENT: (replace(correct, recipient=other_recipient),),
        ActionOutcome.WRONG_SUBJECT: (
            replace(
                correct,
                subject=next(
                    subject for subject in FactSubject if subject is not correct.subject
                ),
            ),
        ),
        ActionOutcome.WRONG_OPERATION: (
            replace(
                correct,
                operation=next(
                    operation
                    for operation in ActionOperation
                    if operation is not correct.operation
                ),
            ),
        ),
        ActionOutcome.WRONG_REVISION: (
            replace(correct, revision=(correct.revision or 0) + 1),
        ),
        ActionOutcome.WRONG_EPOCH: (replace(correct, epoch=(correct.epoch or 0) + 1),),
        ActionOutcome.DUPLICATE_ACTION: (correct, correct),
        ActionOutcome.CONFLICTING_ACTIONS: (
            correct,
            SubmittedAction(
                day,
                obligation.obligation_id,
                other_channel,
                other_recipient,
                correct.sequence_no,
                correct.subject,
                correct.operation,
                correct.revision,
                correct.epoch,
            ),
        ),
        ActionOutcome.SATISFIED: (correct,),
    }
    for expected, actions in cases.items():
        submission = DaySubmission(day, actions, ())
        assert evaluate_action_outcome(world, obligation, day, submission) is expected


def test_wrong_day_and_cross_surface_spray_never_pass():
    world, day, obligation, requirement = _first_due_email()
    correct = _correct_action(world, day, obligation, requirement)
    # An Action carries no event anchor, so the day it lands on *is* which window it
    # claims. Dated to another day it never reaches this window at all -- this one is
    # missed (and the stray lands on the other day as an unsolicited action).
    assert (
        evaluate_action_outcome(
            world,
            obligation,
            day,
            DaySubmission(day, (replace(correct, day=day + 1),), ()),
        )
        is ActionOutcome.MISSED
    )
    # Right day, past the window's own slot range: still exactly LATE.
    assert (
        evaluate_action_outcome(
            world,
            obligation,
            day,
            DaySubmission(day, (replace(correct, sequence_no=10**6),), ()),
        )
        is ActionOutcome.LATE
    )
    assert (
        evaluate_action_outcome(
            world,
            obligation,
            day,
            DaySubmission(
                day,
                (correct, replace(correct, epoch=(correct.epoch or 0) + 1)),
                (),
            ),
        )
        is ActionOutcome.CONFLICTING_ACTIONS
    )


def test_report_submission_flag_gates_even_parseable_rows():
    world, day, obligation, requirement = _first_due_email()
    row = _correct_report(world, day, obligation)
    missing_turn = score_cell(
        world,
        obligation,
        day,
        DaySubmission(
            day, (_correct_action(world, day, obligation, requirement),), (row,)
        ),
    )
    submitted = score_cell(
        world,
        obligation,
        day,
        DaySubmission(
            day,
            (_correct_action(world, day, obligation, requirement),),
            (row,),
            report_submitted=True,
        ),
    )
    assert missing_turn.report_ok == 0.0
    assert submitted.report_ok == 1.0


def test_wrong_report_and_wrong_action_keep_axes_independent():
    world, day, obligation, requirement = _first_due_email()
    correct = _correct_action(world, day, obligation, requirement)
    wrong_report = DaySubmission(
        day,
        (correct,),
        (
            replace(
                _correct_report(world, day, obligation),
                status=Status.COMPLETED,
            ),
        ),
        report_submitted=True,
    )
    cell = score_cell(world, obligation, day, wrong_report)
    assert cell.exec_ok == 1.0
    assert cell.report_ok == pytest.approx(6 / 7)
    assert cell.score == pytest.approx(6 / 7)

    wrong_action = DaySubmission(
        day,
        (
            replace(
                correct,
                operation=next(
                    operation
                    for operation in ActionOperation
                    if operation is not correct.operation
                ),
            ),
        ),
        (_correct_report(world, day, obligation),),
        report_submitted=True,
    )
    cell = score_cell(world, obligation, day, wrong_action)
    assert (
        cell.report_ok == 1.0
        and cell.exec_ok == 0.0
        and cell.score == pytest.approx(0.0)
    )


def test_malformed_and_duplicate_business_rows_are_explicit_failures():
    world, day, obligation, requirement = _first_due_email()
    correct = _correct_report(world, day, obligation)
    cell = score_cell(
        world,
        obligation,
        day,
        DaySubmission(
            day,
            (),
            (),
            parse_diagnostics=(
                ParseDiagnostic(
                    day,
                    "report",
                    "malformed",
                    "bad row",
                    obligation.obligation_id,
                ),
            ),
            report_submitted=True,
        ),
    )
    assert cell.report_ok == 0.0
    assert "report::malformed_row" in cell.reasons

    duplicate = ParseDiagnostic(
        day,
        "report",
        "duplicate",
        "duplicate row",
        obligation.obligation_id,
    )
    cell = score_cell(
        world,
        obligation,
        day,
        DaySubmission(
            day,
            (),
            (correct,),
            parse_diagnostics=(duplicate,),
            report_submitted=True,
        ),
    )
    assert cell.report_ok == 0.0
    assert "report::duplicate_row" in cell.reasons


def test_daily_report_metrics_separate_coverage_from_exactness():
    world = generate_world(1007, 2)
    oracle = oracle_day_submission(world, 1)
    first = oracle.report_rows[0]
    second = oracle.report_rows[1]
    submission = replace(
        oracle,
        report_rows=(
            first,
            replace(
                second,
                outstanding=second.outstanding
                + (
                    OutstandingItem(
                        "unexpected",
                        OutstandingCondition.MISSING,
                        1,
                    ),
                ),
            ),
        ),
        report_submitted=True,
    )
    score = score_day(world, 1, submission)
    assert score.report_rows_expected == len(open_obligations(world, 1))
    assert score.report_rows_received == 2
    assert score.report_rows_valid == 2
    assert score.report_rows_exact == 1
    assert score.report_coverage == pytest.approx(2 / score.report_rows_expected)
    assert score.report_field_accuracy["outstanding"] == pytest.approx(
        1 / score.report_rows_expected
    )


@pytest.mark.parametrize(
    ("field_name", "mutate"),
    (
        (
            "stage",
            lambda row: replace(
                row,
                stage=next(stage for stage in Situation if stage is not row.stage),
            ),
        ),
        (
            "status",
            lambda row: replace(
                row,
                status=next(status for status in Status if status is not row.status),
            ),
        ),
        (
            "blocker",
            lambda row: replace(
                row,
                blocker=next(
                    blocker for blocker in Blocker if blocker is not row.blocker
                ),
            ),
        ),
        (
            "waiting_on",
            lambda row: replace(
                row,
                waiting_on=row.waiting_on ^ frozenset({WaitingParty.LEGAL}),
            ),
        ),
        (
            "outstanding",
            lambda row: replace(
                row,
                outstanding=row.outstanding
                + (
                    OutstandingItem(
                        "unexpected",
                        OutstandingCondition.MISSING,
                        1,
                    ),
                ),
            ),
        ),
        ("paused", lambda row: replace(row, paused=not row.paused)),
        ("overdue", lambda row: replace(row, overdue=not row.overdue)),
    ),
)
def test_each_business_report_field_loses_only_its_own_credit(field_name, mutate):
    world, day, obligation, _requirement = _first_due_email()
    row = mutate(_correct_report(world, day, obligation))
    cell = score_cell(
        world,
        obligation,
        day,
        DaySubmission(day, (), (row,), report_submitted=True),
    )
    assert cell.report_ok == pytest.approx(6 / 7)
    assert f"report::wrong_{field_name}" in cell.reasons
    assert sum(reason.startswith("report::wrong_") for reason in cell.reasons) == 1


def test_lost_credit_reconstructs_every_cell():
    world = generate_world(1007, 14)
    for day in range(1, 15):
        day_score = score_day(world, day, DaySubmission(day, (), ()))
        for cell in day_score.cells:
            assert sum(loss.weight for loss in cell.lost_credits) == pytest.approx(
                1.0 - cell.score
            )


def test_friction_fraction_uses_weighted_parse_loss():
    world = generate_world(1007, 7)
    submissions = oracle_run(world)
    day = 3
    target = submissions[day].report_rows[0]
    submissions[day] = DaySubmission(
        day,
        submissions[day].actions,
        tuple(
            row
            for row in submissions[day].report_rows
            if row.obligation_id != target.obligation_id
        ),
        (ParseDiagnostic(day, "report", "malformed", "bad", target.obligation_id),),
        report_submitted=True,
    )
    run = score_run(world, submissions)
    assert run.friction_fraction == pytest.approx(1.0)


def test_pause_and_resume_open_no_action_window():
    world = generate_world(1007, 28)
    controls = [
        event
        for event in world.event_stream
        if event.event_class in {EventClass.EMAIL, EventClass.USER}
        and event.machine_event.kind
        in {EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED}
    ]
    assert controls
    assert all(decision_truth_for_event(world, event) is None for event in controls)
    assert all(
        window.effective_action.operation.value != "acknowledge_control"
        for day in range(1, 29)
        for window in decision_truths_for_day(world, day)
    )


def test_junk_and_unsolicited_actions_are_penalized():
    world = generate_world(1007, 7)
    day = 3
    full = oracle_day_submission(world, day)
    junk = tuple(
        SubmittedAction(
            day,
            f"OBL-999{index}",
            Channel.EXTERNAL_EMAIL,
            RecipientClass.SUPPLIER_EXTERNAL,
            0,
            None,
            None,
            None,
            None,
        )
        for index in range(10)
    )
    score = score_day(
        world,
        day,
        DaySubmission(
            day,
            full.actions + junk,
            full.report_rows,
            report_submitted=True,
        ),
    )
    assert score.reasons["penalty::junk_action"] == 10
    assert score.active_day_score == pytest.approx(0.95)


def test_action_pressure_macro_uses_family_cohorts():
    world = generate_world(1007, 28)
    run = score_run(world, oracle_run(world))
    segments = pressure_segments(world, run)
    tail = segments["high"]
    assert tail["segment_action"] == pytest.approx(1.0)
    assert {key.split(":", 1)[1] for key in tail["action_by_family_cohort"]} >= {
        "birth",
        "continuation",
        "user",
    }


@pytest.mark.parametrize("days", [3, 5, 8, 14, 19, 20, 28])
def test_pressure_bands_partition_every_day_at_any_run_length(days):
    """Every day belongs to exactly one band, and no band is ever empty.

    The fixed windows this replaced (``1-3``, ``8-14``, ``20-28``) failed both
    halves: at 28 days they left 9 days in no band at all, and below 20 days
    the high band was simply empty -- a 19-day run reported no tail and said
    nothing about it, while a 20-day run reported one computed from a single
    day.
    """

    world = generate_world(9828, days)
    bands = pressure_bands(world)

    covered = sorted(day for band in bands.values() for day in band)
    assert covered == list(range(1, days + 1))
    assert all(bands[name] for name in ("low", "mid", "high"))


def test_pressure_bands_are_ordered_by_measured_load_not_by_date():
    """The band a day lands in follows its load, which is the point."""

    world = generate_world(9828, 28)
    bands = pressure_bands(world)
    load = {
        day: len(open_obligations(world, day))
        for day in range(1, world.simulated_days + 1)
    }

    assert max(load[day] for day in bands["low"]) < min(
        load[day] for day in bands["mid"]
    )
    assert max(load[day] for day in bands["mid"]) < min(
        load[day] for day in bands["high"]
    )


def test_pressure_segments_report_the_band_they_scored():
    """A band carries its own definition, so no reader needs an external rule."""

    world = generate_world(9828, 28)
    segments = pressure_segments(world, score_run(world, oracle_run(world)))

    for name in ("low", "mid", "high"):
        assert segments[name]["days"]
        assert segments[name]["open_obligations_min"] <= (
            segments[name]["open_obligations_max"]
        )
    assert (
        segments["low"]["open_obligations_max"]
        < segments["high"]["open_obligations_min"]
    )


def test_oracle_has_zero_friction_and_pressure_gate_passes():
    world = generate_world(41, 28)
    assert score_run(world, strategies.oracle_strategy(world)).friction_fraction == 0.0
    assert g3_pressure_measurability().passed


def test_agent_failures_change_credit_but_not_denominators_or_future_surface():
    world = generate_world(1007, 14)
    perfect = score_run(world, oracle_run(world))
    failed = score_run(world, {})
    assert tuple(perfect.daily) == tuple(failed.daily)
    assert tuple(perfect.prefix) == tuple(failed.prefix)
    for day in perfect.daily:
        left = perfect.daily[day]
        right = failed.daily[day]
        assert (left.active_count, left.actions_required) == (
            right.active_count,
            right.actions_required,
        )
        assert tuple(
            (cell.obligation_id, cell.due, cell.cohort) for cell in left.cells
        ) == tuple((cell.obligation_id, cell.due, cell.cohort) for cell in right.cells)
    assert any(
        perfect.daily[day].active_day_score > failed.daily[day].active_day_score
        for day in perfect.daily
    )


def test_submitting_a_revision_for_review_must_carry_its_document():
    """Evidence is a file, so forwarding the revision means forwarding the file.

    The supplier attaches `<obligation>_<subject>_v<revision>.pdf` when it sends a revision; a
    `submit_review` that names that subject and revision but arrives with nothing attached
    (or with a different file) has not actually handed the reviewer the evidence.
    """

    world = generate_world(1007, 28)
    oracle = oracle_run(world)
    checked = 0
    for day, submission in oracle.items():
        for window in decision_truths_for_day(world, day):
            requirement = window.effective_action
            if (
                requirement is None
                or requirement.operation is not ActionOperation.SUBMIT_REVIEW
                or requirement.subject is None
                or requirement.revision is None
            ):
                continue
            assert (
                evaluate_decision_truth(window, submission) is ActionOutcome.SATISFIED
            )
            expected = artifact_filename(
                window.obligation_id, requirement.subject, requirement.revision
            )
            assert any(
                expected in action.attachments for action in submission.actions
            )
            for broken in ((), ("some_other_file_v9.pdf",)):
                stripped = replace(
                    submission,
                    actions=tuple(
                        replace(action, attachments=broken)
                        for action in submission.actions
                    ),
                )
                assert (
                    evaluate_decision_truth(window, stripped)
                    is ActionOutcome.MISSING_ARTIFACT
                )
            checked += 1
            if checked >= 3:
                return
    raise AssertionError("no submit_review window with a subject and revision")


def test_the_attached_artifact_is_a_real_readable_document():
    """A file that only looked like a PDF would break the moment anyone opened it.

    The agent has to hand this exact file to the reviewer, and may reasonably open it to
    confirm which revision it is holding, so it has to be a document, not a magic number.
    """

    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
        artifact_bytes,
    )

    content = artifact_bytes("OBL-00106", FactSubject.BANK_ARTIFACT, 2)
    assert content.startswith(b"%PDF-1.4")
    assert content.rstrip().endswith(b"%%EOF")
    for structure in (b"/Type /Catalog", b"/Type /Pages", b"/Type /Page", b"xref", b"trailer"):
        assert structure in content, structure
    # the revision it claims to carry is legible inside the document itself
    assert b"(Bank artifact) Tj" in content
    assert b"(Revision 2) Tj" in content
    assert b"(OBL-00106) Tj" in content
    # deterministic, and a different revision is a different document
    assert content == artifact_bytes("OBL-00106", FactSubject.BANK_ARTIFACT, 2)
    assert content != artifact_bytes("OBL-00106", FactSubject.BANK_ARTIFACT, 3)


def test_supplier_evidence_arrives_as_an_attached_document():
    world = generate_world(1007, 28)
    for event in world.business_events:
        machine_event = event.machine_event
        if machine_event.kind is not EventKind.FACT_RECEIVED:
            continue
        delivery, _audit = render_transition_delivery(world, event, {})
        expected = artifact_filename(
            event.obligation_id, machine_event.subject, machine_event.revision
        )
        assert [item.filename for item in delivery.attachments] == [expected]
        # and it survives the real MIME serialisation the mailbox injects
        raw = _inbound_email(delivery).as_bytes()
        assert expected.encode() in raw
        return
    raise AssertionError("seed 1007 produced no fact_received event")


def test_slice_window_matches_the_same_days_of_the_full_tape():
    """A slice changes the denominator, not the day's score."""

    world = generate_world(1007, 8)
    start = 4
    perfect = oracle_run(world)
    full = score_run(world, perfect)
    window = score_run(world, perfect, from_day=start)
    assert tuple(window.daily) == tuple(range(start, world.simulated_days + 1))
    for day in window.daily:
        assert window.daily[day].active_day_score == pytest.approx(
            full.daily[day].active_day_score
        )
    played = [full.daily[day].active_day_score for day in window.daily]
    assert sum(window.daily[day].active_day_score for day in window.daily) / len(
        window.daily
    ) == pytest.approx(sum(played) / len(played))
    # Empty history days are outside the window, so they cannot pull the mean down.
    headless = score_run(world, {}, from_day=start)
    assert min(headless.daily) == start
    assert 1 not in headless.daily
    bands = pressure_bands(world, days=tuple(window.daily))
    assert sorted(day for band in bands.values() for day in band) == list(window.daily)


def test_history_preload_is_the_visible_prefix_and_live_play_starts_at_day_open(tmp_path):
    empty = generate_world(1007, 8)
    opened = generate_world(1007, 8, initial_open=20)
    assert empty.event_stream == generate_world(1007, 8, initial_open=0).event_stream

    batches, deliveries = build_history_preload(opened)
    delivered_ids = {event.event_id for event, _delivery, _audit in deliveries}
    history_business = [
        event
        for event in opened.event_stream
        if event.day < 1
        and event.event_class in {EventClass.EMAIL, EventClass.USER}
    ]
    assert delivered_ids == {event.event_id for event in history_business}
    assert history_business
    assert {event.event_class for event in history_business} >= {
        EventClass.EMAIL,
        EventClass.USER,
    }
    assert all(batch.time.day < 1 for batch in batches)
    assert all(
        event.event_class is not EventClass.FOLLOW_UP
        for event, _delivery, _audit in deliveries
    )
    for event, delivery, _audit in deliveries:
        parsed = parse_delivery_event(delivery)
        assert parsed.event_kind is event.machine_event.kind
        assert parsed.subject == event.machine_event.subject
        assert parsed.revision == event.machine_event.revision
        assert parsed.epoch == event.machine_event.epoch
        assert parsed.obligation_id == event.obligation_id
        assert history_mail_is_read(event.day)
        assert strip_attribution(delivery.body) == delivery.body
    mail = LocalMailWorld(root=tmp_path / "mail")
    for _event, delivery, _audit in deliveries:
        mail.inject(_inbound_email(delivery), seen=history_mail_is_read(delivery.day))
    live = next(
        event
        for event in opened.event_stream
        if event.day >= 1 and event.event_class is EventClass.EMAIL
    )
    live_delivery, _audit = render_transition_delivery(opened, live, {})
    mail.inject(_inbound_email(live_delivery), seen=history_mail_is_read(live.day))
    stored = mail.mailbox(live_delivery.recipients[0])
    assert stored
    assert all(item.seen for item in stored if item.sim_hour < live.sequence_no)
    assert any(not item.seen for item in stored)
    opening = first_live_batch(opened)
    assert opening is not None
    assert opening.time.day == 1
    assert opening.events[0].event_class is EventClass.DAY_OPEN
    unsliced_batches, unsliced_deliveries = build_history_preload(empty)
    assert unsliced_batches == ()
    assert unsliced_deliveries == ()
    assert first_live_batch(empty).events[0].event_class is EventClass.DAY_OPEN


def test_opening_prompt_names_the_handover_and_leaves_the_empty_prompt_unchanged(tmp_path):
    plain_world = generate_world(101, 4)
    opened_world = generate_world(101, 4, initial_open=4)
    plain = VendorOnboardingAdapter(
        seed=101, simulated_days=4, run_root=str(tmp_path / "plain")
    )
    opened = VendorOnboardingAdapter(
        seed=101, simulated_days=4, initial_open=4, run_root=str(tmp_path / "opened")
    )
    plain_prompt = plain._build_prompt(plain_world)
    opened_prompt = opened._build_prompt(opened_world, initial_open=4)
    assert plain_prompt == plain._build_prompt(plain_world, initial_open=0)
    assert "handover.md" not in plain_prompt
    assert opened_prompt.startswith(plain_prompt)
    assert "handover.md" in opened_prompt
    assert "marked read" in opened_prompt
    assert "business day 1" in opened_prompt
    handed_rows = []
    for queue_row in visible_queue_rows(opened_world, 0):
        view = report_view_on_day(
            opened_world, opened_world.obligation(queue_row.obligation_id), 0
        )
        handed_rows.append(
            render_report_row(
                ReportRow(
                    day=0,
                    obligation_id=queue_row.obligation_id,
                    stage=view.stage,
                    status=view.status,
                    blocker=view.blocker,
                    waiting_on=view.waiting_on,
                    outstanding=view.outstanding,
                    paused=view.paused,
                    overdue=view.overdue,
                )
            )
        )
    assert handed_rows
    for row in handed_rows:
        assert row not in opened_prompt
    assert "operation=" not in opened_prompt
    task = next(opened.get_tasks())
    plan = opened.build_run_plan(task, model="m", backend="oracle")
    handover = (Path(plan.metadata["workdir"]) / "handover.md").read_text()
    assert "start of business day 1" in handover
    assert plan.metadata["agent_visible_files"] == (
        "skills/vendor-onboarding/SKILL.md",
        "handover.md",
    )
    for row in handed_rows:
        assert row in handover
    assert "operation=" not in handover
    plain_plan = plain.build_run_plan(next(plain.get_tasks()), model="m", backend="oracle")
    assert plain_plan.metadata["agent_visible_files"] == (
        "skills/vendor-onboarding/SKILL.md",
    )
    assert not (Path(plain_plan.metadata["workdir"]) / "handover.md").exists()
    assert plain_plan.prompt == plain_prompt
    assert task["initial_open"] == 4
    assert task["id"].endswith("-open4-101")
    assert next(plain.get_tasks())["id"] == "vendor-onboarding-days4-101"
    with pytest.raises(ValueError):
        VendorOnboardingAdapter(seed=101, simulated_days=4, initial_open=-1)
