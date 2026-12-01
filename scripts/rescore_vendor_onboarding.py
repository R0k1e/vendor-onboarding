#!/usr/bin/env python
"""Offline rescore of a Vendor Onboarding semantic-pressure result.

Reconstructs the world from the stored seed/days and re-scores the stored structured
submissions with the current scorer. Use after a scorer change to re-derive scores/curves on a
saved run without re-running the agent.

    uv run python scripts/rescore_vendor_onboarding.py path/to/result.json [--write] [--calibration-output-dir DIR]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from dataclasses import fields as dataclass_fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_framework.adapters.vendor_onboarding_adapter import (
    VendorOnboardingAdapter,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    generate_world,
    open_obligations,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    ParseDiagnostic,
    ReportRow,
    SubmittedAction,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Blocker,
    Channel,
    FactSubject,
    OutstandingCondition,
    OutstandingItem,
    RecipientClass,
    Situation,
    Status,
    WaitingParty,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    agent_policy_sha256,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    CONTRACT_VERSION,
)
from eval_framework.benchmarks.onboarding.kernel.queueing import QueueingKnobs
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    SCORE_CONTRACT,
    pressure_segments,
    score_run,
    unpenalized_score,
)


def _corr(xs: list, ys: list) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    n = len(pairs)
    if n < 2:
        return 0.0
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    sx = sum((x - mx) ** 2 for x, _ in pairs) ** 0.5
    sy = sum((y - my) ** 2 for _, y in pairs) ** 0.5
    return cov / (sx * sy) if sx and sy else 0.0


def _deserialize(submissions: dict) -> dict[int, DaySubmission]:
    out: dict[int, DaySubmission] = {}
    for day_str, sub in submissions.items():
        day = int(day_str)
        if "report_submitted" not in sub:
            raise ValueError(
                f"day {day}: current contract requires report_submitted in saved submissions"
            )
        actions = tuple(
            SubmittedAction(
                day=day,
                obligation_id=a["obligation_id"],
                channel=Channel(a["channel"]),
                recipient=RecipientClass(a["recipient"]),
                sequence_no=int(a["sequence_no"]),
                subject=FactSubject(a["subject"]) if a["subject"] else None,
                operation=(ActionOperation(a["operation"]) if a["operation"] else None),
                revision=int(a["revision"]) if a["revision"] is not None else None,
                epoch=int(a["epoch"]) if a["epoch"] is not None else None,
                attachments=tuple(a.get("attachments") or ()),
            )
            for a in sub.get("actions", [])
        )
        rows = tuple(
            ReportRow(
                day=day,
                obligation_id=r["obligation_id"],
                stage=Situation(r["stage"]),
                status=Status(r["status"]),
                blocker=Blocker(r["blocker"]),
                waiting_on=frozenset(WaitingParty(value) for value in r["waiting_on"]),
                outstanding=tuple(
                    OutstandingItem(
                        item["subject"],
                        OutstandingCondition(item["condition"]),
                        (
                            int(item["revision"])
                            if item["revision"] is not None
                            else None
                        ),
                    )
                    for item in r["outstanding"]
                ),
                paused=bool(r["paused"]),
                overdue=bool(r.get("overdue", False)),
            )
            for r in sub.get("report_rows", [])
        )
        diagnostics = tuple(
            ParseDiagnostic(
                day,
                item["surface"],
                item["reason"],
                item.get("raw", ""),
                item.get("obligation_id"),
            )
            for item in sub.get("parse_diagnostics", [])
        )
        out[day] = DaySubmission(
            day,
            actions,
            rows,
            diagnostics,
            report_submitted=bool(sub.get("report_submitted", False)),
        )
    return out


def _knobs_from_result(result: dict) -> QueueingKnobs | None:
    """Reconstruct the exact arrival/lifespan knobs the run used, so the rebuilt world matches
    the stored submissions. Without this the world defaults to the current production knobs and a
    run made under different knobs is scored against the wrong WIP curve (garbage scores)."""
    raw = result.get("queueing_knobs")
    if not raw:
        return None
    fields = {f.name for f in dataclass_fields(QueueingKnobs)}
    kw = {k: v for k, v in raw.items() if k in fields}
    return QueueingKnobs(**kw)


def _rescore_one(path: Path, write: bool, allow_partial: bool = False) -> dict:
    result = json.loads(path.read_text())
    if result.get("contract_version") != CONTRACT_VERSION:
        raise ValueError(
            f"{path}: result predates {CONTRACT_VERSION}; old action/reply semantics cannot "
            "be rescored under the hard-cut contract"
        )
    seed = int(result["seed"])
    days = int(result["simulated_days"])
    initial_open = int(result.get("initial_open") or 0)
    if initial_open < 0:
        raise ValueError(f"{path}: initial_open {initial_open} is negative")
    completed_through = result.get("completed_through_day")
    scored_days = int(completed_through) if completed_through is not None else days
    if scored_days < days and not allow_partial:
        raise ValueError(
            f"{path}: interrupted partial is audit-only "
            f"({scored_days}/{days} submitted days); pass --allow-partial "
            "for prefix-only scoring"
        )
    if write and scored_days < days:
        raise ValueError(f"{path}: refusing --write on an interrupted partial")
    knobs = _knobs_from_result(result)
    if knobs is None:
        raise ValueError(f"{path}: current contract result is missing queueing_knobs")
    expected_policy_sha = agent_policy_sha256()
    if result.get("agent_policy_sha256") != expected_policy_sha:
        raise ValueError(f"{path}: agent policy SHA mismatch")
    world = generate_world(seed, days, knobs, initial_open=initial_open)
    submissions = _deserialize(result.get("submissions", {}))
    submissions = {
        day: submission
        for day, submission in submissions.items()
        if 1 <= day <= scored_days
    }
    missing_days = set(range(1, scored_days + 1)) - set(submissions)
    if missing_days:
        raise ValueError(
            f"{path}: completed result is missing submission days {sorted(missing_days)}"
        )
    rs = score_run(world, submissions, through_day=scored_days)
    pressure = pressure_segments(world, rs) if scored_days == days else None
    diagnostics = VendorOnboardingAdapter._diagnostics(
        world, submissions, rs, through_day=scored_days
    )
    overall = (
        sum(rs.daily[d].active_day_score for d in rs.daily) / len(rs.daily)
        if rs.daily
        else 0.0
    )
    daily_scores = tuple(rs.daily.values())
    mean_daily_action = (
        sum(day.action_score for day in daily_scores) / len(daily_scores)
        if daily_scores
        else 0.0
    )
    mean_daily_report = (
        sum(day.report_score for day in daily_scores) / len(daily_scores)
        if daily_scores
        else 0.0
    )
    mean_daily_unpenalized = (
        sum(
            unpenalized_score(
                day.action_score,
                day.report_score,
                due=bool(day.actions_required),
            )
            for day in daily_scores
        )
        / len(daily_scores)
        if daily_scores
        else 0.0
    )
    score_contract = dict(SCORE_CONTRACT)
    trajectory = [
        {
            "day": d,
            "active_day_score": rs.daily[d].active_day_score,
            "report_score": rs.daily[d].report_score,
            "report_coverage": rs.daily[d].report_coverage,
            "report_rows_expected": rs.daily[d].report_rows_expected,
            "report_rows_received": rs.daily[d].report_rows_received,
            "report_rows_valid": rs.daily[d].report_rows_valid,
            "report_rows_exact": rs.daily[d].report_rows_exact,
            "report_duplicate_rows": rs.daily[d].report_duplicate_rows,
            "report_unexpected_rows": rs.daily[d].report_unexpected_rows,
            "report_field_accuracy": rs.daily[d].report_field_accuracy,
            "action_score": rs.daily[d].action_score,
            "prefix_score": rs.prefix.get(d),
            "wip": len(open_obligations(world, d)),
            "actions_required": rs.daily[d].actions_required,
            **VendorOnboardingAdapter._daily_action_composition(world, d),
            "top_failure_reasons": rs.daily[d].reasons.most_common(5),
        }
        for d in range(1, scored_days + 1)
    ]
    if write:
        result["initial_open"] = initial_open
        result.pop("slice_start_day", None)
        result["score"] = overall
        result["mean_daily_action_score"] = mean_daily_action
        result["mean_daily_report_score"] = mean_daily_report
        result["mean_daily_global_penalty"] = mean_daily_unpenalized - overall
        result["score_contract"] = score_contract
        result["daily_score_trajectory"] = trajectory
        result["friction_fraction"] = rs.friction_fraction
        result["pressure_segments"] = pressure
        result.update(diagnostics)
        result.update(
            VendorOnboardingAdapter._session_migration_diagnostics(
                world,
                submissions,
                result.get("provider_health"),
            )
        )
        result["lost_credit"] = [
            {
                "obligation_id": loss.obligation_id,
                "day": loss.day,
                "axis": loss.axis,
                "reason": loss.reason,
                "weight": loss.weight,
                "friction": loss.friction,
            }
            for loss in rs.lost_credits
        ]
        result["decision_ledger"] = VendorOnboardingAdapter._decision_ledger(
            world, submissions, through_day=scored_days
        )
        path.write_text(json.dumps(result, indent=2, default=str))
    return {
        "path": str(path),
        "seed": seed,
        "days": days,
        "score": overall,
        "mean_daily_action_score": mean_daily_action,
        "mean_daily_report_score": mean_daily_report,
        "mean_daily_global_penalty": mean_daily_unpenalized - overall,
        "score_contract": score_contract,
        "friction_fraction": rs.friction_fraction,
        "trajectory": trajectory,
        "pressure_segments": pressure,
        "completed_through_day": scored_days,
        **diagnostics,
        "top_failure_reasons": rs.reasons.most_common(12),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="result.json path(s) or glob(s)")
    ap.add_argument(
        "--write", action="store_true", help="write rescored score back into the JSON"
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="score only completed_through_day without treating it as a full run",
    )
    ap.add_argument(
        "--pressure-shape-check", action="store_true", help="print the pressure-shape verdict"
    )
    ap.add_argument(
        "--correlations",
        action="store_true",
        help="print corr(wip, report_score) and corr(actions_required, action_score)",
    )
    ap.add_argument("--calibration-output-dir", default=None)
    args = ap.parse_args()

    paths: list[Path] = []
    for pattern in args.results:
        paths.extend(Path(p) for p in glob.glob(pattern) or [pattern])
    invalid = [str(path) for path in paths if not path.is_file()]
    if invalid:
        ap.error(f"result file(s) not found: {', '.join(invalid)}")
    reports = [_rescore_one(path, args.write, args.allow_partial) for path in paths]
    for r in reports:
        seg = r["trajectory"]
        n = len(seg)
        pressure = r["pressure_segments"]
        if pressure is None:
            print(
                f"{Path(r['path']).name}: prefix_score={r['score']:.4f} "
                f"completed_days={n} partial=true"
            )
            if args.pressure_shape_check:
                print("  Pressure shape [INVALID] partial prefixes cannot prove full pressure shape")
        else:
            head = pressure["low"]["pressure_score"]
            mid = pressure["mid"]["pressure_score"]
            tail = pressure["high"]["pressure_score"]
            print(
                f"{Path(r['path']).name}: score={r['score']:.4f} head={head:.3f} mid={mid:.3f} "
                f"tail={tail:.3f} pressure_macro=true"
            )
        if args.correlations:
            wip = [x["wip"] for x in seg]
            areq = [x.get("actions_required") for x in seg]
            rep = [x.get("report_score") for x in seg]
            act = [x.get("action_score") for x in seg]
            print(
                f"  corr(wip, report_score)          = {_corr(wip, rep):+.3f}  (expect negative)"
            )
            print(
                f"  corr(actions_required, action_s) = {_corr(areq, act):+.3f}  (expect negative)"
            )
        if args.pressure_shape_check and pressure is not None:
            shape_ok = n >= 20 and head > mid > tail and tail < 0.6 * head
            report_coverage_ok = not any(
                pressure[segment]["missing_report_families"]
                for segment in ("mid", "high")
            )
            present_cohorts = {
                key.rsplit(":", 1)[-1]
                for segment in ("low", "mid", "high")
                for key in pressure[segment]["action_by_family_cohort"]
            }
            action_coverage_ok = present_cohorts >= {"birth", "continuation", "user"}
            coverage_ok = report_coverage_ok and action_coverage_ok
            verdict = "PASS" if (shape_ok and coverage_ok) else "FAIL"
            print(
                f"  Pressure shape [{verdict}] curve-shape(head>mid>tail, tail<0.6*head)={shape_ok} "
                f"family-report-coverage={report_coverage_ok} "
                f"action-cohort-coverage={action_coverage_ok} (days={n})"
            )

    if args.calibration_output_dir:
        out = Path(args.calibration_output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(reports, indent=2, default=str))
        print(f"calibration artifact written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
