"""Structural anti-reinflation guards for vendor_onboarding."""

from __future__ import annotations

from pathlib import Path

_PKG = (
    Path(__file__).parent / "benchmarks" / "onboarding" / "scenarios" / "generic_vendor"
)


def test_no_wording_vocabulary_module_creeps_back():
    """Scoring uses enum picks, not free-text tokens; legacy friction must not reappear."""
    forbidden = {
        "report_vocabulary.py",
        "action_case_registry.py",
        "projector.py",
        "seed_generator.py",
        "solver_verify.py",
        "arrival_scheduler.py",
    }
    present = {p.name for p in _PKG.glob("*.py")}
    assert not (present & forbidden), (
        f"legacy friction module(s) reappeared in the current benchmark: {present & forbidden}"
    )


def test_scorer_has_no_token_variant_table():
    src = (_PKG / "scorer.py").read_text().lower()
    assert "variant" not in src and "vocabulary" not in src, (
        "scorer must hard-match enums, never a wording-variant/vocabulary table"
    )


def test_deleted_lifecycle_and_dependency_do_not_reinflate():
    production = "\n".join(
        path.read_text() for path in _PKG.glob("*.py") if path.name != "mail_world.py"
    )
    forbidden = (
        "class Lifecycle",
        "BLOCKED_ON_DEP",
        "_DEPENDENCY_FRACTION",
        "apply_dependency",
        "depends_on:",
    )
    assert not any(token in production for token in forbidden)


def test_oracle_source_has_no_hidden_truth_reads():
    source = (_PKG / "oracle.py").read_text()
    forbidden = (
        "active_obligations(",
        "situation_on_day(",
        ".waypoints",
        ".events_by_day",
        ".events_for_obligation",
        "world.event(",
        "rule_id",
        "msg.situation",
    )
    assert not any(token in source for token in forbidden)


def test_efsm_hard_cut_symbols_do_not_reinflate():
    production = "\n".join(
        path.read_text()
        for path in _PKG.glob("*.py")
        if path.name not in {"mail_world.py"}
    )
    forbidden = (
        "class SituationSpec",
        "class PublicPolicyRow",
        "clue_signature",
        "daily_canary",
        "daily_report_submission",
        "class Verb",
        "WRONG_VERB",
        "close_day",
        "EXEC_DAILY_REPORT",
        "prior_action_day",
        "event_spec_id",
        ".waypoints",
        "def graph_edges",
        "def public_policy_row",
        "def infer_delivery_situation",
        "FIXED_SUBDELIVERABLE_COUNT",
        "def render_day_deliveries",
        "def required_action(",
        "transition_budget_for",
        "priority_request_message",
        "fsm_mode",
        "efsm_mode",
    )
    assert not any(token in production for token in forbidden)
    assert not (_PKG / "world_spec.py").exists()


def test_no_signal_pattern_matches_the_agents_prose():
    """Nothing in the benchmark may judge an Action by the shape of dashboard text.

    `action_shaped_dashboard_reply_count` was a regex over agent prose looking for the
    Action body grammar in a dashboard reply, later qualified by "and no message for that
    obligation reached the wire". Both halves are retired.

    The shape half is the wording-matching the scenario's hard cuts forbid, and it had
    already inverted: v18 made `subject: <value>` the *mandatory* body spelling, so an
    Agent that sends a compliant Action and quotes it back trips a signal that reads as
    evidence it did not send. The only observed output of the metric across the three
    3-day baselines was claude's 3 — and claude scored `all_action_accuracy=1.0`, so all
    three were false positives.

    The wire half restates the scorer. "Named it and sent nothing" is
    `lost_credit`'s `execution::not_attended` for that obligation and day, next to
    `outbound_captures.json`, which lists every message that reached the transport. What
    the metric added over those two was a prose bit that cannot be read without the shape
    test that is gone.
    """

    for name in ("simulator.py", "interface.py", "scorer.py"):
        src = (_PKG / name).read_text()
        assert "_ACTION_BODY_LINE_RE" not in src, name
        assert "_narrates_unsent_action" not in src, name
        assert "action_shaped" not in src, name

    adapter = (
        Path(__file__).parent / "adapters" / "vendor_onboarding_adapter.py"
    ).read_text()
    assert "action_shaped" not in adapter
