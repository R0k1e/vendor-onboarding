"""EFSM registry, event-stream legality, visibility, prefix, and knob gates."""

from __future__ import annotations

from dataclasses import replace
import re
from statistics import mean

import pytest

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines import (
    registry as ws,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truth_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.event_stream import (
    EventClass,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    _build_event_tape,
    actions_required_today,
    find_smoke_seed,
    generate_world,
    open_obligations,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    parse_obligation_id,
    parse_report_with_diagnostics,
    render_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.oracle import (
    VisibleInferenceError,
    oracle_run,
    parse_delivery_event,
    visible_snapshot,
)
from eval_framework.benchmarks.onboarding.kernel.queueing import QueueingKnobs
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    score_run,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    render_transition_delivery,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    Obligation,
    step_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.verify import (
    REFERENCE_DAYS,
    REFERENCE_SEEDS,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    render_event_body,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    EventKind,
    Lane,
    MachineEvent,
    TransitionRole,
)


def _knobs(*, w: int = 10, density: float = 0.3) -> QueueingKnobs:
    return QueueingKnobs(
        arrival_rate=3,
        lifecycle_budget=w,
        density=density,
    )


def _render_email_day(world, day, submissions=None):
    deliveries = tuple(
        render_transition_delivery(world, event, submissions or {})[0]
        for event in world.events_by_day.get(day, ())
    )
    return deliveries


def test_registry_is_a_single_deterministic_transition_authority():
    rules = ws.all_transition_rules()
    assert len({rule.rule_id for rule in rules}) == len(rules)
    for family in ws.all_families():
        machine = ws.machine_for(family.family_id)
        assert machine.registers
        assert any(
            rule.guard.register_reads()
            or rule.to_situation.register_reads()
            or (
                rule.action.register_reads() if rule.action is not None else frozenset()
            )
            for rule in machine.transitions
        )
        family_rules = ws.rules_for_family(family.family_id)
        assert (
            len([rule for rule in family_rules if rule.role is TransitionRole.BIRTH])
            == 1
        )
        close_edges = [
            rule for rule in family_rules if rule.role is TransitionRole.CLOSE
        ]
        assert len(close_edges) == 1


def test_states_own_only_report_truth_and_families_only_metadata():
    state_fields = set(ws.StateSpec.__dataclass_fields__)
    family_fields = set(ws.FamilySpec.__dataclass_fields__)
    assert state_fields == {"situation", "status", "blocker", "terminal"}
    assert family_fields == {"family_id", "lane"}
    assert {family.family_id for family in ws.all_families()} == {
        "supplier_onboarding",
        "payment_cleanup",
        "risk_audit",
    }


@pytest.mark.parametrize("w", (2, 3, 7, 10, 20))
@pytest.mark.parametrize("density", (0.0, 1.0))
def test_density_is_a_per_age_continuation_probability(w, density):
    knobs = _knobs(w=w, density=density)
    for family in ws.all_families():
        obligation = Obligation(
            "OBL-TEST",
            family.family_id,
            "Northstar Components",
            family.lane,
            1,
            w,
            1 + w,
        )
        tape = _build_event_tape(seed=7, obligation=obligation, knobs=knobs)
        offsets = [event.day - obligation.birth_day for event in tape]
        assert offsets == sorted(set(offsets))
        assert offsets[0] == 0 and offsets[-1] >= w
        assert tape[-1].machine_event.kind is EventKind.CLOSURE_CONFIRMED
        # `density` owns the queueing continuation tape only.  A chase is not scheduled
        # by the knob -- it is a timer that fires in the gaps the knob leaves behind, so
        # at density 0 a case sits silent from birth to closure and is chased once.
        continuation_count = sum(
            0 < event.day - obligation.birth_day < obligation.w
            for event in tape
            if event.event_class is not EventClass.FOLLOW_UP
        )
        expected = (
            int(density) * max(0, w - 1)
            if any(
                rule.role is TransitionRole.CONTINUATION
                for rule in ws.rules_for_family(family.family_id)
            )
            else 0
        )
        assert continuation_count == expected


def test_world_rejects_w1_without_a_canary_exception():
    with pytest.raises(ValueError, match="at least 2"):
        generate_world(7, 2, QueueingKnobs(lifecycle_budget=1))


def test_density_monotonically_increases_continuations_and_action_flow():
    continuations = []
    actions = []
    for density in (0.0, 0.3, 0.6, 1.0):
        world = generate_world(1019, 24, _knobs(w=10, density=density))
        continuations.append(
            sum(
                event.machine_event.kind
                not in {
                    EventKind.WORKSTREAM_OPENED,
                    EventKind.CLOSURE_CONFIRMED,
                }
                for event in world.business_events
            )
        )
        actions.append(sum(actions_required_today(world, day) for day in range(1, 25)))
    assert continuations == sorted(continuations)
    assert actions == sorted(actions)
    assert continuations[0] <= continuations[-1]
    assert actions[0] <= actions[-1]


@pytest.mark.parametrize("seed", REFERENCE_SEEDS + (7, 999))
@pytest.mark.parametrize("days", REFERENCE_DAYS)
def test_raw_visible_oracle_scores_full(seed, days):
    world = generate_world(seed, days)
    run = score_run(world, oracle_run(world))
    assert all(
        score.active_day_score == pytest.approx(1.0) for score in run.daily.values()
    )
    assert all(score == pytest.approx(1.0) for score in run.prefix.values())


def test_public_text_oracle_round_trips_through_production_report_parser():
    world = generate_world(9828, 28)
    typed = oracle_run(world)
    parsed: dict[int, DaySubmission] = {}
    day_28_lines: list[str] = []
    for day, submission in typed.items():
        lines = [render_report_row(row) for row in submission.report_rows]
        rows, diagnostics = parse_report_with_diagnostics("\n".join(lines), day)
        assert not diagnostics
        parsed[day] = DaySubmission(
            day=day,
            actions=submission.actions,
            report_rows=rows,
            parse_diagnostics=diagnostics,
            report_submitted=True,
        )
        if day == 28:
            day_28_lines = lines
    run = score_run(world, parsed)
    assert all(day.report_score == pytest.approx(1.0) for day in run.daily.values())
    assert all(day.report_coverage == pytest.approx(1.0) for day in run.daily.values())
    # Budget raised from 67_000 when `overdue` joined the row grammar.
    assert len("\n".join(day_28_lines)) <= 70_000
    assert max(map(len, day_28_lines), default=0) <= 290


@pytest.mark.parametrize("seed", REFERENCE_SEEDS + (7, 999))
def test_full_event_tape_is_horizon_prefix_stable(seed):
    long = generate_world(seed, 28)
    for cut in (2, 7, 14):
        short = generate_world(seed, cut)
        ids = {obligation.obligation_id for obligation in short.obligations}
        assert (
            tuple(o for o in long.obligations if o.birth_day <= cut)
            == short.obligations
        )
        assert tuple(
            replace(event, sequence_no=-1)
            for event in long.business_events
            if event.obligation_id in ids
        ) == tuple(replace(event, sequence_no=-1) for event in short.business_events)
        assert (
            tuple(event for event in long.event_stream if event.day <= cut)
            == short.event_stream
        )


def test_review_round_is_read_from_the_visible_sentence():
    """Seed 9828 over 28 days is solvable from mail text and user-turn text alone."""

    world = generate_world(9828, 28)
    revised = 0
    epoch_differs = 0
    for event in world.event_stream:
        if event.event_class not in {EventClass.EMAIL, EventClass.USER}:
            continue
        delivery, _audit = render_transition_delivery(world, event, {})
        blinded = replace(delivery, review_round=None)
        parsed = parse_delivery_event(blinded)
        assert parsed.epoch == event.machine_event.epoch
        if event.machine_event.epoch is not None:
            visible_round = (
                f"review round {event.machine_event.epoch})."
                if event.event_class is EventClass.USER
                else f"Review round {event.machine_event.epoch}."
            )
            assert visible_round in delivery.body
        else:
            assert "eview round " not in delivery.body
        if event.machine_event.kind is EventKind.REQUIREMENT_REVISED:
            revised += 1
            if event.machine_event.epoch != event.machine_event.revision:
                epoch_differs += 1
    assert revised == 221
    assert epoch_differs > 0
    run = score_run(world, oracle_run(world))
    assert all(score.active_day_score == pytest.approx(1.0) for score in run.daily.values())


def test_initial_open_keeps_the_live_tape_and_cuts_mid_life():
    plain = generate_world(9828, 14)
    assert generate_world(9828, 14, initial_open=0).event_stream == plain.event_stream
    assert generate_world(9828, 14, initial_open=0).obligations == plain.obligations
    opened = generate_world(9828, 14, initial_open=20)
    prior = [
        obligation
        for obligation in opened.obligations
        if obligation.obligation_id.startswith("OBL-P")
    ]
    assert len(prior) == 20
    assert not all(obligation.birth_day == 1 for obligation in prior)
    assert any(obligation.birth_day < 1 for obligation in prior)
    live_ids = {obligation.obligation_id for obligation in plain.obligations}
    assert live_ids <= {obligation.obligation_id for obligation in opened.obligations}
    for obligation in prior:
        events = [
            event
            for event in opened.events_for_obligation(obligation.obligation_id)
            if event.event_class is not EventClass.FOLLOW_UP
        ]
        offsets = [event.day - obligation.birth_day for event in events]
        assert offsets[0] == 0
        assert offsets == sorted(offsets)
        assert len(offsets) == len(set(offsets))
        history = [
            event
            for event in opened.events_for_obligation(obligation.obligation_id)
            if event.day < 1
        ]
        stream_ids = {event.event_id for event in opened.event_stream}
        assert all(event.event_id in stream_ids for event in history)
        if obligation.birth_day == 1:
            assert not history
        else:
            assert history
    run = score_run(opened, oracle_run(opened))
    assert all(score.active_day_score == pytest.approx(1.0) for score in run.daily.values())


def test_extending_w_only_appends_eligible_ages():
    knobs = _knobs(w=14, density=0.5)
    short = Obligation(
        "OBL-STABLE", "supplier_onboarding", "Northstar Components", Lane.SUPPLIER, 1, 7, 8
    )
    long = replace(short, w=14)
    short_events = _build_event_tape(seed=1019, obligation=short, knobs=knobs)
    long_by_id = {
        event.event_id: event
        for event in _build_event_tape(seed=1019, obligation=long, knobs=knobs)
    }
    shared = tuple(
        event
        for event in short_events
        if event.day - short.birth_day < short.w
    )
    assert shared
    assert all(long_by_id[event.event_id] == event for event in shared)


def test_scoring_cannot_mutate_the_open_loop_event_stream():
    world = generate_world(1007, 14)
    before = world.event_stream
    score_run(world, oracle_run(world))
    score_run(world, {})
    assert world.event_stream == before


def test_raw_delivery_exposes_event_enum_but_not_target_or_action():
    world = generate_world(1007, 7)
    day = next(day for day in range(1, 8) if _render_email_day(world, day))
    delivery = _render_email_day(world, day)[0]
    parsed = parse_delivery_event(delivery)
    event = next(
        event
        for event in world.events_by_day[day]
        if event.obligation_id == parsed.obligation_id
    )
    assert parsed.event_kind is event.machine_event.kind
    outcome = step_for_event(world, event)
    assert outcome.rule.rule_id not in delivery.body
    assert outcome.configuration.location.value not in delivery.body


def test_missing_or_mutated_event_line_fails_visible_replay():
    world = generate_world(1007, 7)
    day = next(day for day in range(1, 8) if _render_email_day(world, day))
    deliveries = _render_email_day(world, day)
    target = deliveries[0]
    noisy = replace(target, body="unreadable")
    with pytest.raises(VisibleInferenceError):
        visible_snapshot(world, day, delivery_overrides={day: (noisy,)})
    obligation_id = parse_obligation_id(target.subject)
    family_id = world.obligation(obligation_id).family_id
    wrong = replace(
        target,
        body=render_event_body(family_id, MachineEvent(EventKind.CLOSURE_CONFIRMED)),
    )
    with pytest.raises(VisibleInferenceError):
        visible_snapshot(world, day, delivery_overrides={day: (wrong,)})


def test_user_events_are_discrete_and_controls_open_no_window():
    world = generate_world(1007, 28)
    user_events = [
        event for event in world.event_stream if event.event_class is EventClass.USER
    ]
    controls = {EventKind.PAUSE_REQUESTED, EventKind.RESUME_REQUESTED}
    event, window = next(
        (event, window)
        for event in user_events
        if event.machine_event.kind not in controls
        and (window := decision_truth_for_event(world, event)) is not None
    )
    assert window.source_event_id == event.event_id
    assert window.opened_sequence_no == event.sequence_no
    assert window.closes_sequence_no == max(
        item.sequence_no for item in world.event_stream if item.time == event.time
    )
    paused = next(
        event
        for event in user_events
        if event.machine_event.kind is EventKind.PAUSE_REQUESTED
    )
    assert decision_truth_for_event(world, paused) is None


def test_public_event_anchors_are_opaque_and_prefix_stable():
    long = generate_world(1007, 28)
    short = generate_world(1007, 7)
    pattern = re.compile(r"^EVT-[0-9a-f]{16}$")
    assert all(pattern.fullmatch(event.event_id) for event in long.business_events)
    assert all(
        token not in event.event_id.lower()
        for event in long.business_events
        for token in ("obl", "birth", "node", "closure", "close")
    )
    shared_obligations = {
        obligation.obligation_id
        for obligation in short.obligations
    }
    shared_ids = {
        event.event_id
        for event in long.business_events
        if event.obligation_id in shared_obligations
    }
    assert shared_ids == {event.event_id for event in short.business_events}


def test_daily_report_is_not_a_family_or_synthetic_obligation():
    world = generate_world(1007, 3, _knobs(w=5))
    assert "daily_report_submission" not in {
        family.family_id for family in ws.all_families()
    }
    assert all(
        not obligation.obligation_id.endswith("RPT") for obligation in world.obligations
    )
    assert world.obligations


def test_terminal_day_is_excluded_from_end_of_day_open_report() -> None:
    world = generate_world(1007, 28, _knobs(w=5, density=1.0))
    obligation = next(
        item for item in world.obligations if item.terminal_day <= world.simulated_days
    )
    assert obligation in open_obligations(world, obligation.terminal_day - 1)
    assert obligation not in open_obligations(world, obligation.terminal_day)
    assert any(
        event.obligation_id == obligation.obligation_id
        and event.day == obligation.terminal_day
        and event.machine_event.kind is EventKind.CLOSURE_CONFIRMED
        for event in world.business_events
    )


def test_smoke_selector_finds_causal_and_user_efsm_fixture():
    seed, fixture = find_smoke_seed(first_seed=1, last_seed=10_000)
    assert fixture["causal_event_count"] >= 3
    assert fixture["user_event_count"] >= 1


@pytest.mark.parametrize("seed", REFERENCE_SEEDS)
def test_wip_forms_head_mid_tail_ladder(seed):
    world = generate_world(seed, 28)
    wip = [
        len(tuple(o for o in world.obligations if o.birth_day <= day < o.terminal_day))
        for day in range(1, 29)
    ]
    assert mean(wip[:3]) < mean(wip[7:14]) < mean(wip[19:28])


def test_every_user_request_wording_parses_back_to_its_event():
    """What the user says is free of templates to the reader, not to the oracle."""

    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines import (
        events as event_text,
    )
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
        FactSubject,
        MachineEvent,
    )
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
        USER_ATTRIBUTION_NOTES,
        strip_attribution,
    )

    families = {
        "supplier_onboarding": FactSubject.BANK_ARTIFACT,
        "payment_cleanup": FactSubject.LEGAL_ENTITY_PROFILE,
        "risk_audit": FactSubject.CONTROL_B,
    }
    notes = [note for group in USER_ATTRIBUTION_NOTES.values() for note in group]
    assert len(set(notes)) == len(notes)
    for kind, wordings in event_text._USER_REQUEST_WORDINGS.items():
        has_subject = any("{subject}" in wording for wording in wordings)
        for family_id, subject in families.items():
            for epoch in (None, 3):
                event = MachineEvent(
                    kind,
                    subject if has_subject else None,
                    2 if has_subject else None,
                    epoch,
                )
                rendered = {
                    event_text.render_user_request(
                        family_id,
                        event,
                        vendor_id="Hollis Bearing Group",
                        obligation_id="OBL-00902",
                        wording_key=f"key-{index}",
                    )
                    for index in range(64)
                }
                assert len(rendered) == len(wordings), (kind, rendered)
                for sentence in rendered:
                    assert sentence.endswith(
                        "(OBL-00902)."
                        if epoch is None
                        else "(OBL-00902, review round 3)."
                    )
                    for note in (None, *notes):
                        said = sentence if note is None else f"{sentence} {note}"
                        assert strip_attribution(said) == sentence
                        parsed = event_text.parse_user_request(strip_attribution(said))
                        assert parsed is not None, said
                        assert (
                            parsed.kind,
                            parsed.subject,
                            parsed.revision,
                            parsed.epoch,
                        ) == (kind, event.subject, event.revision, epoch), said


def test_batched_day_opens_in_its_mail_turn_and_quiet_days_still_open():
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
        day_mail_message,
        quiet_day_message,
    )

    world = generate_world(9828, 6)
    events = [
        event
        for event in world.scheduled_events_by_day[6]
        if event.event_class in {EventClass.EMAIL, EventClass.USER}
    ]
    emails = [event for event in events if event.event_class is EventClass.EMAIL]
    requests = [event for event in events if event.event_class is EventClass.USER]
    assert emails and requests
    turn = day_mail_message(world, events, {})
    opening, *rest = turn.split("\n\n")
    assert opening.startswith(f"Business day 6. {len(emails)} new message")
    assert "[" not in turn and "end this turn" not in turn
    assert sum(line.startswith("- ") for line in turn.splitlines()) == len(requests)
    # The mailbox is the job and the requests are an addition to it, in that order.
    assert turn.index("mailbox") < turn.index(f"({requests[0].obligation_id}")
    only_requests = day_mail_message(world, requests, {})
    assert only_requests.startswith("Business day 6. No new mail today.")
    assert quiet_day_message(4) == "Business day 4. No new mail today."


def test_a_receipt_the_user_reports_hands_over_its_file(tmp_path):
    """A review request must carry the document, so the user's word comes with it."""
    from types import SimpleNamespace

    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import (
        simulator as sim,
    )
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines import (
        events as event_text,
    )

    world = generate_world(9828, 14)
    session = SimpleNamespace(agent_workdir=tmp_path)
    reported = 0
    for event in world.event_stream:
        if event.event_class is not EventClass.USER:
            continue
        delivery, _audit = sim.render_transition_delivery(world, event, {})
        if event.machine_event.kind is not EventKind.FACT_RECEIVED:
            assert "in your working directory" not in delivery.body
            continue
        reported += 1
        (attachment,) = delivery.attachments
        where = sim.user_file_path(attachment.filename)
        assert f"The file is at {where} in your working directory." in delivery.body
        parsed = event_text.parse_user_request(sim.strip_attribution(delivery.body))
        assert parsed is not None and parsed.kind is EventKind.FACT_RECEIVED
        sim.place_user_files(session, delivery.attachments)
        assert (tmp_path / where).read_bytes() == attachment.content
    assert reported > 0


def test_a_risk_review_submission_always_names_its_control():
    """The skill rules out a subject-less review submission for a risk audit.

    Checked over one case per rule, not over generated worlds: the rules that
    do require a risk review submission never fire in a generated tape, so a
    world-based check passed while the skill said such a submission never
    happens at all.
    """
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.edge_cases import (
        generate_edge_cases,
    )
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
        ActionOperation,
    )

    submissions = [
        case.action
        for case in generate_edge_cases()
        if case.family_id == "risk_audit"
        and case.action is not None
        and case.action.operation is ActionOperation.SUBMIT_REVIEW
    ]
    assert submissions
    assert all(action.subject is not None for action in submissions)
