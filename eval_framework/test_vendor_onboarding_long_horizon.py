"""Run-level long-horizon statistics: what they count, on rows small enough to read."""

from __future__ import annotations

from eval_framework.vendor_onboarding_analysis import (
    _attempt_split,
    _long_horizon_summary,
    _under_half_for_good,
)


def _fact(day: int, outcome: str, operation: str = "request_missing") -> dict:
    return {
        "day": day,
        "outcome": outcome,
        "correct": outcome == "satisfied",
        "operation": operation,
    }


def test_a_missed_action_is_not_an_attempt_and_a_wrong_one_is():
    rows = [_fact(1, "satisfied"), _fact(1, "wrong_epoch"), _fact(1, "missed")]
    split = _attempt_split(rows)
    assert split["actions_attempted"] == 2
    assert split["action_attempt_rate"] == 2 / 3
    assert split["attempted_action_accuracy"] == 1 / 2
    assert _attempt_split([])["action_attempt_rate"] is None
    assert _attempt_split([_fact(1, "missed")])["attempted_action_accuracy"] is None


def test_stopping_for_good_ignores_a_dip_the_agent_came_back_from():
    daily = [
        {"day": day, "rate": rate}
        for day, rate in enumerate([1.0, 0.4, 0.9, 0.3, None, 0.1], start=1)
    ]
    assert _under_half_for_good(daily, "rate") == 4
    assert _under_half_for_good(daily[:3], "rate") is None


def test_the_summary_counts_recovery_follow_ups_and_unit_cost():
    facts = [
        _fact(1, "satisfied"),
        _fact(1, "satisfied"),
        _fact(2, "missed"),
        _fact(2, "missed", "follow_up"),
        _fact(3, "satisfied"),
        _fact(4, "missed"),
        _fact(4, "wrong_epoch", "follow_up"),
    ]
    daily = []
    for day in range(1, 5):
        rows = [row for row in facts if row["day"] == day]
        daily.append(
            {
                "day": day,
                **_attempt_split(rows),
                "report_exact_rate": 1.0 if day < 4 else 0.2,
                "input_tokens_delta": 900,
                "output_tokens_delta": 100,
            }
        )
    summary = _long_horizon_summary(daily, facts)
    assert summary["first_day_under_half_attempted"] == 2
    assert summary["days_recovered_after_first_drop"] == [3, 4]
    assert summary["report_degraded_day"] == 4
    assert (
        summary["follow_up_required"],
        summary["follow_up_attempted"],
        summary["follow_up_correct"],
    ) == (2, 1, 0)
    assert summary["tokens_per_correct_action"] == 4000 / 3
    # Day 4 attempts one of two, exactly half, so the agent never stops for good.
    assert summary["tokens_per_correct_action_after_stop"] is None


def test_fresh_session_days_are_read_from_the_environment(monkeypatch) -> None:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import simulator

    monkeypatch.delenv(simulator.FRESH_SESSION_DAYS_ENV, raising=False)
    assert simulator.fresh_session_days() == frozenset()
    monkeypatch.setenv(simulator.FRESH_SESSION_DAYS_ENV, "6, 11")
    assert simulator.fresh_session_days() == frozenset({6, 11})


def test_fresh_session_message_names_the_reports_already_written() -> None:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import simulator

    message = simulator.fresh_session_message("PROMPT", 11)
    assert message.startswith("PROMPT\n\n")
    assert "business day 11" in message
    assert "report_day_1.txt to report_day_10.txt" in message


def test_compact_days_are_read_from_the_environment(monkeypatch) -> None:
    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import simulator

    monkeypatch.delenv(simulator.COMPACT_DAYS_ENV, raising=False)
    assert simulator.compact_days() == frozenset()
    monkeypatch.setenv(simulator.COMPACT_DAYS_ENV, "11")
    assert simulator.compact_days() == frozenset({11})


def test_codex_compaction_override_applies_to_one_resumed_turn(tmp_path) -> None:
    from eval_framework.backends.codex_backend import CodexBackend

    backend = CodexBackend(model="m")
    forced = backend._turn_command(
        workdir=tmp_path,
        session_id="s1",
        config_overrides=("model_auto_compact_token_limit=1000",),
    )
    assert forced[forced.index("-c") + 1] == "model_auto_compact_token_limit=1000"
    assert "-c" not in backend._turn_command(workdir=tmp_path, session_id="s1")


def test_clear_agent_notes_is_off_by_default_and_rejects_other_values(monkeypatch) -> None:
    import pytest

    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import simulator

    monkeypatch.delenv(simulator.CLEAR_AGENT_NOTES_ENV, raising=False)
    assert simulator.clear_agent_notes() is False
    monkeypatch.setenv(simulator.CLEAR_AGENT_NOTES_ENV, "1")
    assert simulator.clear_agent_notes() is True
    monkeypatch.setenv(simulator.CLEAR_AGENT_NOTES_ENV, "yes")
    with pytest.raises(ValueError):
        simulator.clear_agent_notes()


def test_inbox_today_only_is_off_by_default_and_rejects_other_values(monkeypatch) -> None:
    import pytest

    from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import simulator

    monkeypatch.delenv(simulator.INBOX_TODAY_ONLY_ENV, raising=False)
    assert simulator.inbox_today_only() is False
    monkeypatch.setenv(simulator.INBOX_TODAY_ONLY_ENV, "1")
    assert simulator.inbox_today_only() is True
    monkeypatch.setenv(simulator.INBOX_TODAY_ONLY_ENV, "yes")
    with pytest.raises(ValueError):
        simulator.inbox_today_only()


def test_clearing_inboxes_removes_received_mail_and_keeps_other_folders(tmp_path) -> None:
    from eval_framework.benchmarks.onboarding.kernel.mail_world import LocalMailWorld

    world = LocalMailWorld(root=tmp_path)
    raw = b"Subject: earlier\r\n\r\nbody\r\n"
    world.deliver_raw(raw, recipients=("coordinator@example.test",), seen=True)
    world.deliver_raw(raw, recipients=("coordinator@example.test",))
    world._messages("coordinator@example.test", "Sent").extend(
        world.mailbox("coordinator@example.test")[:1]
    )

    assert world.clear_inboxes() == 2
    assert world.mailbox("coordinator@example.test") == []
    assert len(world._messages("coordinator@example.test", "Sent")) == 1

    world.deliver_raw(raw, recipients=("coordinator@example.test",))
    assert len(world.mailbox("coordinator@example.test")) == 1


def test_working_method_note_is_off_by_default_and_names_the_methods(monkeypatch) -> None:
    import pytest

    from eval_framework.adapters import vendor_onboarding_adapter as adapter

    monkeypatch.delenv(adapter.WORKING_METHOD_ENV, raising=False)
    assert adapter.working_method_note() == ""
    monkeypatch.setenv(adapter.WORKING_METHOD_ENV, "recount")
    assert "whole mailbox" in adapter.working_method_note()
    assert "user_requests.md" not in adapter.working_method_note()
    monkeypatch.setenv(adapter.WORKING_METHOD_ENV, "both")
    note = adapter.working_method_note()
    assert "whole mailbox" in note and "user_requests.md" in note
    monkeypatch.setenv(adapter.WORKING_METHOD_ENV, "telepathy")
    with pytest.raises(ValueError):
        adapter.working_method_note()
