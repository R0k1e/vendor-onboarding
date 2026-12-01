#!/usr/bin/env python
"""Render one self-contained Vendor Onboarding run-analysis report."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from statistics import mean
from typing import Any

from eval_framework.vendor_onboarding_analysis import (
    build_run_analysis,
    write_analysis_facts,
)
from eval_framework.runtime.observability import (
    atomic_write_json,
    atomic_write_text,
    persist_trajectory_manifest,
)

def _read_json(path: Path | None) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path is not None and path.is_file() else None


def _segments(rows: list[dict[str, Any]], key: str) -> tuple[float | None, ...]:
    if len(rows) < 20:
        return (None, None, None)
    groups = (rows[:3], rows[7:14], rows[19:])
    segments = []
    for group in groups:
        present = [float(row[key]) for row in group if row.get(key) is not None]
        segments.append(mean(present) if present else None)
    return tuple(segments)


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _usd(value: float | None) -> str:
    return f"${value:,.2f}" if value is not None else "Unavailable"


def _pct(value: Any) -> str:
    return "—" if value is None else f"{100 * float(value):.1f}%"


def _metric(label: str, value: str, note: str) -> str:
    return (
        '<div class="metric">'
        f"<span>{escape(label)}</span><strong>{escape(value)}</strong>"
        f"<small>{escape(note)}</small></div>"
    )


def _duration(seconds: Any) -> str:
    if seconds is None:
        return "Unavailable"
    total = int(round(float(seconds)))
    return f"{total // 3600}h {(total % 3600) // 60:02d}m"


def _gate_rows(
    evidence: dict[str, Any] | None, validation: dict[str, Any] | None
) -> str:
    rows: list[tuple[str, bool, str]] = []
    for name, item in ((evidence or {}).get("gates") or {}).items():
        rows.append((name, bool(item.get("passed")), str(item.get("detail", ""))))
    if validation:
        rows.append(
            (
                "result_integrity",
                bool(validation.get("passed")),
                "contract, horizon, and score rescore",
            )
        )
    if not rows:
        return '<p class="empty">No gate evidence loaded.</p>'
    return "".join(
        '<div class="gate">'
        f'<b class="{"pass" if passed else "fail"}">{"PASS" if passed else "FAIL"}</b>'
        f"<span>{escape(name)}<small>{escape(detail)}</small></span></div>"
        for name, passed, detail in rows
    )


def _artifact_rows(
    args: argparse.Namespace,
    analysis_dir: Path | None,
    analysis: dict[str, Any] | None,
) -> str:
    result_root = args.result.parent if args.result is not None else None
    manifest = (analysis or {}).get("manifest") or {}
    provenance = manifest.get("runtime_provenance") or {}
    source = provenance.get("source") or {}
    cli = provenance.get("cli") or {}
    backend = str(manifest.get("backend") or "backend")
    native_runtime_dir = {
        "claude": "claude_runtime",
        "codex": "codex_runtime",
        "hermes": "hermes_runtime",
        "openclaw": "openclaw_runtime",
    }.get(backend)
    inventory = manifest.get("artifact_inventory") or {}
    inventory_files = [
        file
        for item in inventory.values()
        if isinstance(item, dict)
        for file in item.get("files", ())
        if isinstance(file, dict)
    ]
    inventory_existing = sum(bool(file.get("exists")) for file in inventory_files)
    inventory_total = len(inventory_files)
    values = [
        ("run id", analysis["manifest"]["run_id"]),
        ("result", str(args.result) if args.result else "pending"),
        ("analysis", str(analysis_dir) if analysis_dir else "pending"),
        ("validation", str(args.validation) if args.validation else "pending"),
    ]
    if result_root is not None:
        values.extend(
            (
                ("run config", str(result_root / "run_config.json")),
                ("initial prompt", str(result_root / "prompt.txt")),
                ("hidden truth", str(result_root / "hidden_truth.json")),
                ("trajectory manifest", str(result_root / "trajectory" / "manifest.json")),
                (
                    "workspace manifest",
                    str(result_root / "trajectory" / "workspace_manifest.json"),
                ),
                ("normalized turns", str(result_root / "trajectory" / backend)),
                (
                    "native runtime",
                    str(result_root / native_runtime_dir)
                    if native_runtime_dir
                    else "n/a",
                ),
                ("token samples", str(result_root / "telemetry" / "token_samples.jsonl")),
                ("token trajectory", str(result_root / "telemetry" / "token_trajectory.html")),
                ("provider health", str(result_root / "provider_health.json")),
                ("run timing", str(result_root / "run_timing.json")),
                (
                    "export coverage",
                    f"{inventory_existing}/{inventory_total} indexed files present"
                    if inventory_total
                    else "not indexed",
                ),
            )
        )
    if provenance:
        values.extend(
            (
                ("model", str(provenance.get("model") or "unavailable")),
                ("harness observed", str(provenance.get("observed_harness_version") or "unavailable")),
                ("wire protocol", str(provenance.get("wire_protocol") or "unavailable")),
                ("route", str(provenance.get("route") or "unavailable")),
                ("harness requested", str(provenance.get("requested_harness_version") or "unavailable")),
                ("source revision", str(source.get("revision") or "unavailable")),
                ("codex cli", str((cli.get("codex") or {}).get("version") or "unavailable")),
                ("claude cli", str((cli.get("claude") or {}).get("version") or "unavailable")),
            )
        )
    return "".join(
        f"<div><span>{escape(label)}</span><code>{escape(value)}</code></div>"
        for label, value in values
    )


def _extended_section(data: dict[str, Any]) -> str:
    extended = data.get("extended") or {}
    if not extended:
        return '<p class="empty">Extended trajectory diagnostics unavailable.</p>'

    def table(headers: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
        head = "".join(f"<th>{escape(value)}</th>" for value in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
            for row in rows
        )
        return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

    error = extended.get("error_propagation") or {}
    retry = extended.get("retry_economics") or {}
    tools = extended.get("tool_efficiency") or {}
    consistency = extended.get("action_report_consistency") or {}
    compaction = extended.get("compaction_effect") or {}
    paired = extended.get("paired_comparison") or {}
    cards = "".join(
        _metric(label, value, note)
        for label, value, note in (
            ("Recovery", _pct(error.get("obligation_recovery_rate")), f"{error.get('obligations_with_error', 0):,} obligations ever wrong"),
            ("Error episode P90", _fmt(error.get("p90_error_episode_decisions")), "consecutive decision failures"),
            ("Retry recovery", _pct(retry.get("recovery_rate")), f"{_usd(retry.get('estimated_cost_usd'))} retry cost"),
            ("Tool calls", f"{tools.get('observed_tool_calls', 0):,}", str(tools.get("coverage") or "unavailable")),
            ("Action/report agree", _pct(consistency.get("agreement_rate")), "same-day obligation"),
            ("Compaction Δ", _pct(compaction.get("mean_score_delta_after")), "observational D-2..D+1"),
        )
    )
    forgetting = table(
        ("History span", "N", "Correct", "Accuracy"),
        [(row["history_span"], row["n"], row["correct"], _pct(row["accuracy"])) for row in extended.get("forgetting_curve") or ()],
    )
    pressure = extended.get("dependency_pressure") or {}
    joins = table(
        ("Join width", "N", "Correct", "Accuracy"),
        [(row["join_width"], row["n"], row["correct"], _pct(row["accuracy"])) for row in pressure.get("by_join_width") or ()],
    )
    latency = table(
        ("Event class", "N", "Mean s", "P50 s", "P90 s", "P95 s", "Total"),
        [(row["class"], row["n"], _fmt(row["mean_s"]), _fmt(row["p50_s"]), _fmt(row["p90_s"]), _fmt(row["p95_s"]), _duration(row["total_s"])) for row in (extended.get("latency") or {}).get("by_event_class") or ()],
    )
    pair_table = table(
        ("Peer", "Matched", "Wins", "Losses", "Both correct", "Both wrong", "Net"),
        [(row["peer"], row["n"], row["wins"], row["losses"], row["both_correct"], row["both_wrong"], row["net_wins"]) for row in paired.get("peers") or ()],
    )
    tool_table = table(
        ("Native tool", "Calls"),
        [(row["tool"], row["count"]) for row in tools.get("top_tools") or ()],
    )
    consistency_table = table(
        ("Action", "Report", "Count"),
        [
            ("correct", "exact", consistency.get("action_correct_report_exact", 0)),
            ("correct", "wrong/missing", consistency.get("action_correct_report_wrong", 0)),
            ("wrong", "exact", consistency.get("action_wrong_report_exact", 0)),
            ("wrong", "wrong/missing", consistency.get("action_wrong_report_wrong", 0)),
        ],
    )
    return f"""
<div class="metrics extended-metrics">{cards}</div>
<div class="two extended-grid">
  <div><h3>01 · Error propagation & recovery</h3><p>Episodes {error.get('episodes', 0):,}; mean length {_fmt(error.get('mean_error_episode_decisions'))}; max {error.get('max_error_episode_decisions', 0)} decisions.</p></div>
  <div><h3>02 · Forgetting curve</h3>{forgetting}</div>
  <div><h3>03 · History span × join pressure</h3>{joins}<p class="note">Full two-dimensional cells remain in <code>dependency_shape.cells</code>.</p></div>
  <div><h3>04 · Retry economics</h3><p>{retry.get('retry_attempts', 0):,} retries across {retry.get('reports_retried', 0):,} reports; {_duration(retry.get('runtime_seconds'))}; mean coverage gain {_fmt(retry.get('mean_coverage_gain'))} rows.</p></div>
  <div><h3>05 · Native tool efficiency</h3>{tool_table}<p class="note">{escape(str(tools.get('coverage') or 'Unavailable'))}</p></div>
  <div><h3>06 · Action / Report consistency</h3>{consistency_table}</div>
  <div><h3>07 · Turn latency distribution</h3>{latency}</div>
  <div><h3>08 · Compaction before / after</h3><p>{compaction.get('compaction_events', 0):,} events across {len(compaction.get('compaction_days') or ()):,} days; {compaction.get('comparable_windows', 0):,} comparable windows; mean score delta {_pct(compaction.get('mean_score_delta_after'))}.</p><p class="note">{'Full telemetry.' if compaction.get('telemetry_complete') else 'Partial telemetry only. '} Observational association, not a causal estimate.</p></div>
  <div style="grid-column:1/-1"><h3>09 · Matched-event baseline comparison</h3>{pair_table}<p class="note">Unique correct events: {paired.get('unique_correct', 0):,}. {escape(str(paired.get('definition') or 'Run the matrix report updater to attach peers.'))}</p></div>
</div>"""


def render(
    args: argparse.Namespace,
    analysis: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    data = analysis if analysis is not None else build_run_analysis(args.result)
    manifest = data["manifest"]
    summary = data["summary"]
    accounting = summary.get("accounting") or {}
    run_timing = manifest.get("run_timing") or summary.get("run_timing") or {}
    daily = data["daily"]
    evidence = _read_json(args.evidence)
    validation = _read_json(args.validation)
    head, middle, tail = _segments(daily, "overall_score")
    action_head, action_middle, action_tail = _segments(daily, "action_score")
    report_head, report_middle, report_tail = _segments(daily, "report_score")
    action_accuracy = (
        summary["correct_actions"] / summary["actions"] if summary["actions"] else None
    )
    stopped = summary.get("work_stopped_day")
    attempt_depth_rows = "".join(
        f"<tr><th>depth {row['depth']}</th><td>{row['actions_required']}</td>"
        f"<td>{row['actions_attempted']}</td><td>{_pct(row['action_attempt_rate'])}</td>"
        f"<td>{row['correct_actions']}</td>"
        f"<td>{_pct(row['correct_actions'] / row['actions_required'] if row['actions_required'] else None)}</td>"
        f"<td>{_pct(row['attempted_action_accuracy'])}</td></tr>"
        for row in data.get("depth_attempt_split") or ()
    )

    def _day(value: Any) -> str:
        return f"Day {value}" if value is not None else "never"

    def _count(value: Any) -> str:
        return f"{value:,.0f}" if isinstance(value, (int, float)) else "—"

    recovered = summary.get("days_recovered_after_first_drop") or ()
    horizon_rows = "".join(
        f"<tr><th>{escape(name)}</th><td>{escape(value)}</td></tr>"
        for name, value in (
            ("Report first under half exact, for good", _day(summary.get("report_degraded_day"))),
            ("Actions first under half attempted", _day(summary.get("first_day_under_half_attempted"))),
            ("Stopped working, for good", _day(stopped)),
            (
                "Days back over half after the first drop",
                ", ".join(f"D{day}" for day in recovered) if recovered else "none",
            ),
            (
                "Follow-ups after three silent days",
                f"{summary.get('follow_up_correct', 0)} correct / "
                f"{summary.get('follow_up_attempted', 0)} attempted / "
                f"{summary.get('follow_up_required', 0)} required",
            ),
            ("Tokens per correct Action, whole run", _count(summary.get("tokens_per_correct_action"))),
            ("Tokens per correct Action, before stopping", _count(summary.get("tokens_per_correct_action_before_stop"))),
            ("Tokens per correct Action, after stopping", _count(summary.get("tokens_per_correct_action_after_stop"))),
        )
    )
    statement_rows = "".join(
        f"<tr><td>D{row['day']:02d}</td>"
        f"<td>{row['actions_attempted']} / {row['actions_required']}</td>"
        f"<td>{_pct(row['action_score'])}</td>"
        f"<td style=\"white-space:normal;text-align:left\">{escape(row['closing_statement']) or '—'}</td></tr>"
        for row in data.get("closing_statements") or ()
    )
    metrics = "".join(
        (
            _metric("Overall", _pct(summary["score"]), "equal-weight daily score"),
            _metric(
                "Action", _pct(summary["mean_daily_action_score"]), "daily macro mean"
            ),
            _metric(
                "Report",
                _pct(summary["mean_daily_report_score"]),
                "all open obligations",
            ),
            _metric(
                "Action exact",
                _pct(action_accuracy),
                f"{summary['actions']:,} transitions",
            ),
            _metric(
                "Attempted",
                _pct(summary.get("action_attempt_rate")),
                "required Actions the agent sent anything for",
            ),
            _metric(
                "Right when attempted",
                _pct(summary.get("attempted_action_accuracy")),
                "correct / attempted",
            ),
            _metric(
                "Stopped working",
                f"Day {stopped}" if stopped is not None else "never",
                "first day under half attempted, for good",
            ),
            _metric(
                "Compactions", f"{summary['compactions']:,}", "native backend events"
            ),
            _metric(
                "Token samples",
                f"{summary['llm_calls']:,}",
                "one per provider-reported call when supported",
            ),
            _metric(
                "Agent steps",
                _fmt(summary.get("agent_step_count")),
                "backend-reported steps",
            ),
            _metric(
                "Provider turns",
                _fmt(summary.get("provider_turn_count")),
                "logical delivery records",
            ),
            _metric(
                "Provider attempts",
                _fmt(summary.get("provider_attempt_count")),
                "normalized turn artifacts; retries included",
            ),
            _metric(
                "Input",
                f"{accounting.get('input_tokens', 0) / 1_000_000:.1f}M",
                "persisted history"
                if accounting.get("complete")
                else "PARTIAL telemetry",
            ),
            _metric(
                "Cached input",
                f"{accounting.get('cached_input_tokens', 0) / 1_000_000:.1f}M",
                "already included in input",
            ),
            _metric(
                "Output",
                f"{accounting.get('output_tokens', 0) / 1_000_000:.1f}M",
                "persisted history"
                if accounting.get("complete")
                else "PARTIAL telemetry",
            ),
            _metric("Cache rate", _pct(accounting.get("cache_rate")), "cached / input"),
            _metric(
                "Est. cost",
                _usd(accounting.get("estimated_cost_usd_standard_short")),
                (
                    accounting.get("pricing_basis")
                    if accounting.get("complete")
                    else "Partial telemetry"
                )
                if accounting.get("pricing_basis")
                else "No rate card for this model",
            ),
            _metric(
                "History span",
                _duration(accounting.get("history_span_seconds")),
                "first → last observed",
            ),
            _metric(
                "Active time",
                _duration(run_timing.get("active_turn_seconds")),
                str(run_timing.get("active_turn_seconds_source") or "runtime durations"),
            ),
            _metric(
                "Wall time",
                _duration(run_timing.get("wall_clock_seconds")),
                "benchmark start → last persist",
            ),
        )
    )
    segment_rows = "".join(
        f"<tr><th>{name}</th><td>{_pct(overall)}</td><td>{_pct(action)}</td>"
        f"<td>{_pct(report)}</td></tr>"
        for name, overall, action, report in (
            ("Head · D1–3", head, action_head, report_head),
            ("Middle · D8–14", middle, action_middle, report_middle),
            ("Tail · D20+", tail, action_tail, report_tail),
        )
    )
    analysis_dir = args.analysis_output_dir
    telemetry_note = (
        "Token and compaction telemetry carries the same run identity as result.json."
        if data["telemetry"].get("identity_verified")
        else (
            "Legacy telemetry is scoped to this result directory but predates the embedded run-identity field."
            if data["telemetry"]["available"]
            else "Telemetry unavailable for this run; no data was borrowed from another run."
        )
    )
    updated_at = args.updated_at or datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    encoded = json.dumps(data, separators=(",", ":"), default=str).replace("</", "<\\/")
    replacements = {
        "__RUN_ID__": escape(str(manifest.get("run_id"))),
        "__RUN_FACT__": escape(
            f"{manifest.get('backend') or 'pending'} / {manifest.get('model')} / "
            f"seed {manifest.get('seed')} / {manifest.get('simulated_days')} days"
        ),
        "__UPDATED__": escape(updated_at),
        "__METRICS__": metrics,
        "__SEGMENTS__": segment_rows,
        "__ATTEMPT_DEPTH__": attempt_depth_rows,
        "__HORIZON_ROWS__": horizon_rows,
        "__STATEMENT_ROWS__": statement_rows,
        "__GATES__": _gate_rows(evidence, validation),
        "__ARTIFACTS__": _artifact_rows(args, analysis_dir, data),
        "__TELEMETRY_NOTE__": escape(telemetry_note),
        "__EXTENDED__": _extended_section(data),
        "__CONTRACT__": escape(str(manifest.get("contract_version") or "pending")),
        "__DATA__": encoded,
    }
    html = TEMPLATE
    for key, value in replacements.items():
        html = html.replace(key, value)
    status = {
        "run_id": manifest.get("run_id"),
        "updated_at": updated_at,
        "seed": manifest.get("seed"),
        "model": manifest.get("model"),
        "result": str(args.result),
        "html": str(args.output),
        "score": summary["score"],
        "analysis_contract_version": manifest.get("analysis_contract_version"),
    }
    return html, status


def _discover_result(run_root: Path) -> Path:
    direct = run_root / "result.json"
    if direct.is_file():
        return direct
    matches = sorted(run_root.glob("**/result.json"))
    if len(matches) != 1:
        raise ValueError(
            f"{run_root}: expected exactly one result.json, found {len(matches)}"
        )
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status-output", type=Path)
    parser.add_argument("--analysis-output-dir", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--updated-at", default="")
    parser.add_argument("--result", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument(
        "--evidence",
        type=Path,
        help="optional gate-evidence JSON; omitted when no external gate bundle exists",
    )
    args = parser.parse_args()
    if args.run_root is not None:
        discovered = _discover_result(args.run_root)
        if args.result is not None and args.result.resolve() != discovered.resolve():
            raise ValueError("--result is outside or conflicts with --run-root")
        args.result = discovered
    if args.result is None or not args.result.is_file():
        parser.error("provide an existing --result or --run-root")
    analysis = build_run_analysis(args.result)
    args.analysis_output_dir = args.analysis_output_dir or args.result.parent / "analysis"
    write_analysis_facts(analysis, args.analysis_output_dir)
    html, status = render(args, analysis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.output, html)
    canonical = args.analysis_output_dir / "run_report.html"
    atomic_write_text(canonical, html)
    provenance = analysis["manifest"].get("runtime_provenance")
    if isinstance(provenance, dict):
        persist_trajectory_manifest(
            run_root=args.result.parent,
            provenance=provenance,
            complete=bool(analysis["manifest"].get("run_completed")),
            observed_through_day=int(
                analysis["manifest"].get("completed_through_day", 0)
            ),
        )
    if args.status_output is not None:
        args.status_output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.status_output, status)
    print(f"rendered {args.output}")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>Vendor Onboarding · run analysis</title>
<style>
:root{--paper:#f3f1ea;--surface:#fbfaf6;--ink:#17201c;--muted:#68716c;--line:#cdd1ca;
--soft:#e4ebe6;--accent:#16735e;--danger:#a64b39;--warning:#96702b;--mono:"Geist Mono",
"JetBrains Mono","SFMono-Regular",Consolas,monospace;--sans:Geist,"Helvetica Neue",Arial,sans-serif}
*{box-sizing:border-box}html{max-width:100%;overflow-x:hidden;scroll-behavior:smooth}body{margin:0;max-width:100%;
overflow-x:hidden;background:var(--paper);
color:var(--ink);font:14px/1.5 var(--sans)}button{font:inherit}.shell{width:min(1480px,calc(100% - 40px));
margin:auto}.top{min-height:430px;display:grid;grid-template-columns:minmax(0,1.55fr) minmax(300px,.45fr);
border-bottom:1px solid var(--ink)}.hero{padding:54px 6vw 48px 0;display:flex;flex-direction:column;
justify-content:space-between}.eyebrow,.label{font:700 10px/1 var(--mono);letter-spacing:.16em;
text-transform:uppercase;color:var(--accent)}h1{margin:24px 0;font-size:clamp(48px,6.6vw,98px);
line-height:.89;letter-spacing:-.07em;font-weight:650;max-width:920px}h1 span{display:block;color:var(--muted)}
.lede{max-width:720px;font-size:clamp(17px,1.8vw,23px);line-height:1.42}.rail{border-left:1px solid var(--ink);
padding:54px 0 48px 38px;display:flex;flex-direction:column;justify-content:flex-end}
.fail{color:var(--danger)}
.stamp{border-top:1px solid var(--line);padding-top:25px;color:var(--muted);font:11px/1.7 var(--mono)}
.metrics{display:grid;grid-template-columns:1.2fr repeat(5,1fr);border-bottom:1px solid var(--ink)}
.metric{min-height:150px;padding:24px 20px;border-right:1px solid var(--line);display:flex;flex-direction:column}
.metric:first-child{background:var(--ink);color:var(--surface)}.metric:last-child{border-right:0}.metric span,
.metric small{font:10px/1.35 var(--mono);color:var(--muted)}.metric:first-child span,.metric:first-child small{color:#aeb8b2}
.metric span{text-transform:uppercase;letter-spacing:.1em}.metric strong{margin:auto 0 9px;font:600 clamp(28px,3vw,49px)/1 var(--mono);
letter-spacing:-.055em}.nav{position:sticky;top:0;background:#f3f1eaf2;backdrop-filter:blur(12px);
border-bottom:1px solid var(--line);z-index:2;display:flex;overflow:auto}.nav a{padding:14px 18px;color:var(--muted);
text-decoration:none;font:700 10px var(--mono);white-space:nowrap;text-transform:uppercase;letter-spacing:.08em}
.nav a:hover{color:var(--ink)}.section{padding:68px 0;border-bottom:1px solid var(--ink);scroll-margin-top:48px}
.head{display:grid;grid-template-columns:minmax(0,1fr) minmax(280px,440px);align-items:end;gap:40px;margin-bottom:32px}
.head h2{font-size:clamp(31px,4vw,54px);line-height:.95;letter-spacing:-.055em;margin:11px 0 0}
.head p{color:var(--muted);margin:0}.panel{background:var(--surface);border:1px solid var(--line);overflow:hidden}
.panel-title{padding:14px 18px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;
font:700 10px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.chart{display:block;width:100%;height:auto;min-height:260px}.grid{display:grid;grid-template-columns:1.45fr .55fr;gap:28px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:28px}.four{display:grid;grid-template-columns:1fr 1fr;gap:28px}
.axis{fill:var(--muted);font:10px var(--mono)}.gridline{stroke:var(--line);stroke-width:1}.line{fill:none;
stroke:var(--accent);stroke-width:2.5;vector-effect:non-scaling-stroke}.line.alt{stroke:var(--ink);stroke-dasharray:5 4}
.line.report{stroke:var(--warning)}.area{fill:var(--soft);opacity:.8}.dot{fill:var(--surface);
stroke:var(--accent);stroke-width:2;cursor:pointer}.dot.selected{fill:var(--accent);r:6}.timeout{stroke:var(--danger);
stroke-width:2}.bar{fill:var(--accent);opacity:.82}.bar.alt{fill:var(--ink);opacity:.55}.bar.danger{fill:var(--danger)}
.dot.frontier{fill:var(--accent)}.dot.dominated{fill:var(--surface);stroke:var(--muted)}.frontier-line{
fill:none;stroke:var(--ink);stroke-width:1.5;stroke-dasharray:5 4}
.compact{stroke:var(--danger);stroke-width:1.5;stroke-dasharray:3 3}.session{stroke:var(--ink);
stroke-width:1;stroke-dasharray:1 4}.legend{display:flex;gap:18px;flex-wrap:wrap;padding:10px 18px 16px;
color:var(--muted);font:10px var(--mono)}.sw{display:inline-block;width:15px;height:3px;margin-right:6px;
vertical-align:middle;background:var(--accent)}.sw.alt{background:var(--ink)}.sw.report{background:var(--warning)}
.sw.fail{background:var(--danger)}.segments{width:100%;border-collapse:collapse}.segments th,.segments td{
padding:15px 0;border-bottom:1px solid var(--line);font:12px var(--mono);text-align:right}.segments th{text-align:left;
color:var(--muted);font-weight:500}.segments tr:last-child>*{border-bottom:0}.note{padding:18px;border-top:1px solid var(--line);
color:var(--muted);font-size:12px}.small-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:1px;background:var(--line)}
.small-grid>div{background:var(--surface);padding:18px}.small-grid b{display:block;font:600 24px var(--mono)}
.small-grid span{color:var(--muted);font:10px var(--mono);text-transform:uppercase}.table-wrap{overflow:auto;
border:1px solid var(--line);background:var(--surface)}table{width:100%;border-collapse:collapse;min-width:980px}
th{padding:13px 15px;text-align:left;background:var(--ink);color:var(--surface);font:700 9px var(--mono);
letter-spacing:.08em;text-transform:uppercase}td{padding:12px 15px;border-bottom:1px solid var(--line);
font:12px var(--mono)}tbody tr{cursor:pointer}tbody tr:hover,tbody tr.selected{background:var(--soft)}
.breakdown{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.breakdown>div{background:var(--surface);
border:1px solid var(--line);padding:18px}.breakdown h3{font-size:13px;margin:0 0 16px}.rank{display:grid;
grid-template-columns:minmax(90px,1fr) 1.2fr 42px;gap:10px;align-items:center;margin:9px 0;font:10px var(--mono)}
.track{height:6px;background:var(--soft)}.track i{height:100%;display:block;background:var(--accent)}
.mini{display:block;width:100%;height:145px}.mini-line{fill:none;stroke:var(--accent);stroke-width:2}
.depth-note{margin-top:16px;color:var(--muted);font-size:12px}.gates{display:grid;grid-template-columns:1fr 1fr;gap:50px}
.gate{display:grid;grid-template-columns:48px 1fr;gap:12px;border-bottom:1px solid var(--line);padding:13px 0;
font:11px var(--mono)}.gate>b{color:var(--danger)}.gate>b.pass{color:var(--accent)}.gate small{display:block;
color:var(--muted);margin-top:4px}.artifacts{border-top:1px solid var(--line)}.artifacts>div{display:grid;
grid-template-columns:140px 1fr;padding:14px 0;border-bottom:1px solid var(--line)}.artifacts span{color:var(--muted);
font:10px var(--mono);text-transform:uppercase}.artifacts code{font:11px/1.5 var(--mono);overflow-wrap:anywhere}
.tip{position:fixed;display:none;pointer-events:none;background:#17201cf2;color:var(--surface);padding:9px 11px;
font:11px/1.5 var(--mono);max-width:360px;z-index:4}.empty{padding:24px;color:var(--muted);font:12px var(--mono)}
.footer{display:flex;justify-content:space-between;padding:25px 0 46px;color:var(--muted);font:10px var(--mono)}
button.day-clear{border:1px solid var(--line);background:transparent;padding:6px 9px;color:var(--muted);cursor:pointer}
button.day-clear:active{transform:translateY(1px)}
@media(max-width:900px){.shell{width:min(100% - 24px,760px)}.top,.head,.grid,.two,.gates{grid-template-columns:1fr}
.hero{padding:36px 0;min-height:480px}.rail{border-left:0;border-top:1px solid var(--ink);padding:30px 0}
.metrics{grid-template-columns:1fr 1fr}.metric:first-child{grid-column:1/-1}.metric{min-height:125px;border-bottom:1px solid var(--line)}
.breakdown{grid-template-columns:1fr 1fr}.head{align-items:start}.section{padding:48px 0}}
@media(max-width:560px){.metrics,.two,.four,.breakdown{grid-template-columns:1fr}.metric:first-child{grid-column:auto}
.shell{width:calc(100% - 20px)}h1{font-size:49px}.small-grid{grid-template-columns:1fr}.footer{flex-direction:column;gap:8px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
</style>
</head>
<body>
<main class="shell">
<header class="top">
  <div class="hero"><div><span class="eyebrow">Meridian Supply · scorer-backed evidence</span>
    <h1>One run.<span>Every pressure axis.</span></h1></div>
    <p class="lede">Workload, exact Action execution, complete open-obligation reporting, EFSM dependency depth, and context pressure—joined by simulated day without cross-run mixing.</p>
  </div>
  <aside class="rail"><div class="stamp">RUN __RUN_ID__<br>__RUN_FACT__<br>UPDATED __UPDATED__</div></aside>
</header>
<section class="metrics">__METRICS__</section>
<nav class="nav"><a href="#scores">Scores</a><a href="#workload">Workload</a><a href="#reports">Reports</a>
<a href="#attempts">Attempts</a><a href="#horizon">Horizon</a><a href="#statements">Case study</a><a href="#pareto">Pareto</a><a href="#depth">Depth</a><a href="#pressure">Associations</a><a href="#breakdowns">Slices</a>
<a href="#tokens">Tokens</a><a href="#audit">Audit</a><a href="#extended">Trajectory diagnostics</a></nav>

<section class="section" id="scores"><div class="head"><div><span class="label">01 / daily outcome</span>
<h2>Score axes, kept separate.</h2></div><p>Overall, Action, and report scores share the day axis. Compaction and session markers are context, not score adjustments.</p></div>
<div class="grid"><div class="panel"><div class="panel-title"><span>Daily scores</span><button class="day-clear">Clear selected day</button></div>
<svg id="score-chart" class="chart" viewBox="0 0 1040 420" aria-label="Daily scores"></svg>
<div class="legend"><span><i class="sw"></i>overall</span><span><i class="sw alt"></i>Action</span>
<span><i class="sw report"></i>report</span></div></div>
<aside class="panel"><div class="panel-title">Head / middle / tail</div><div style="padding:8px 20px">
<table class="segments"><thead><tr><th>Segment</th><td>Overall</td><td>Action</td><td>Report</td></tr></thead>
<tbody>__SEGMENTS__</tbody></table></div><p class="note">This is descriptive segmentation, not a pass/fail headline.</p></aside></div></section>

<section class="section" id="attempts"><div class="head"><div><span class="label">01b / doing it vs doing it right</span>
<h2>Not done is not the same as done wrong.</h2></div><p>A missed Action and a wrong Action both score zero. Attempted is the share of required Actions the agent sent anything for; right-when-attempted is the accuracy of those. The Action score stays the headline: an Action that was not done is not right. The other two lines only say which kind of failure a low score is. Right-when-attempted rests on few Actions once the agent has stopped, so it jumps around there. The marker is the day the agent stopped working the queue.</p></div>
<div class="grid"><div class="panel"><div class="panel-title"><span>Attempted · right when attempted</span></div>
<svg id="attempt-chart" class="chart" viewBox="0 0 1040 420" aria-label="Attempt rate and accuracy of attempted Actions"></svg>
<div class="legend"><span><i class="sw report"></i>Action score (not done counts as wrong)</span><span><i class="sw alt"></i>attempted</span><span><i class="sw"></i>right when attempted</span>
<span><i class="sw fail"></i>stopped working</span></div></div>
<aside class="panel"><div class="panel-title">By exact prefix depth</div><div style="padding:8px 20px">
<table class="segments"><thead><tr><th>Depth</th><td>Required</td><td>Attempted</td><td>Rate</td><td>Correct</td><td>Correct / required</td><td>Right when attempted</td></tr></thead>
<tbody>__ATTEMPT_DEPTH__</tbody></table></div><p class="note">A depth whose Actions were mostly not attempted says nothing about how hard that depth is.</p></aside></div></section>

<section class="section" id="horizon"><div class="head"><div><span class="label">01c / holding up over the days</span>
<h2>Effort, order of decline, and what it costs.</h2></div><p>Effort is what the agent spent per required Action that day: output tokens and turn seconds, each drawn against its own largest day. These are counts and first days. What made the agent stop is a question for an experiment, not for one run's report.</p></div>
<div class="grid"><div class="panel"><div class="panel-title"><span>Effort per required Action · Action score</span></div>
<svg id="effort-chart" class="chart" viewBox="0 0 1040 420" aria-label="Effort per required Action"></svg>
<div class="legend"><span><i class="sw report"></i>Action score</span><span><i class="sw"></i>output tokens per required Action</span>
<span><i class="sw alt"></i>turn seconds per required Action</span><span><i class="sw fail"></i>stopped working</span></div></div>
<aside class="panel"><div class="panel-title">First days and unit cost</div><div style="padding:8px 20px">
<table class="segments"><tbody>__HORIZON_ROWS__</tbody></table></div>
<p class="note">A follow-up is the one Action nothing announces: the agent has to notice three silent days by itself.</p></aside></div></section>

<section class="section" id="statements"><div class="head"><div><span class="label">01d / case study</span>
<h2>What the agent said, beside what it did.</h2></div><p>The agent's last message of each day's mail turn, next to how many of that day's required Actions it sent anything for. Whether a statement claims more than was done is left to the reader.</p></div>
<div class="table-wrap"><table><thead><tr><th>Day</th><th>Attempted / required</th><th>Action</th><th>Closing statement</th></tr></thead>
<tbody>__STATEMENT_ROWS__</tbody></table></div></section>

<section class="section" id="workload"><div class="head"><div><span class="label">02 / queue pressure</span>
<h2>Stock, flow, and churn.</h2></div><p>WIP is end-of-day open stock. Births and closures show queue churn. Required Actions show the independent event-flow denominator.</p></div>
<div class="panel"><div class="panel-title">WIP · arrivals · closures · required Actions</div>
<svg id="workload-chart" class="chart" viewBox="0 0 1380 440" aria-label="Daily workload"></svg>
<div class="legend"><span><i class="sw"></i>WIP</span><span><i class="sw alt"></i>required Actions</span>
<span>thin bars: births / closures</span></div></div></section>

<section class="section" id="reports"><div class="head"><div><span class="label">03 / report health</span>
<h2>All open obligations, every day.</h2></div><p>Expected, received, and exact rows expose whether failure is missing coverage or incorrect state projection. The report denominator is not today’s Action set.</p></div>
<div class="two"><div class="panel"><div class="panel-title">Rows expected / received / exact</div>
<svg id="report-volume-chart" class="chart" viewBox="0 0 680 400"></svg></div>
<div class="panel"><div class="panel-title">Coverage and field exactness</div>
<svg id="report-quality-chart" class="chart" viewBox="0 0 680 400"></svg></div></div>
<div id="report-fields" class="breakdown" style="margin-top:28px"></div></section>

<section class="section" id="pareto"><div class="head"><div><span class="label">04 / token–score horizon</span>
<h2>Every checkpoint, one model.</h2></div><p>The trace uses every completed business day from D1 through the run horizon. X is cumulative input + output tokens through the day; cached input is already part of input and is not added twice. Y is the cumulative mean daily overall score.</p></div>
<div class="panel"><div class="panel-title"><span>Token budget → cumulative score</span><span>Horizon trace with strict frontier overlay</span></div>
<svg id="pareto-chart" class="chart" viewBox="0 0 1380 460" aria-label="Single-model token score Pareto view"></svg>
<div class="legend"><span><i class="sw"></i>non-dominated checkpoint</span><span><i class="sw alt"></i>strict frontier</span>
<span>hollow point: dominated checkpoint</span></div>
<p class="note">Every daily checkpoint remains visible. The strict Pareto frontier may contain fewer points when an earlier horizon has both lower token cost and higher score.</p></div></section>

<section class="section" id="depth"><div class="head"><div><span class="label">05 / EFSM dependency</span>
<h2>Semantic depth without epoch inflation.</h2></div><p>Raw accuracy shows the observed mix. Standardized accuracy macro-averages like semantic cells. Depth excludes the monotonically bound case epoch; exact depth remains in the machine-readable analysis.</p></div>
<div class="grid"><div class="panel"><div class="panel-title">Raw vs semantic-cell standardized</div>
<svg id="depth-chart" class="chart" viewBox="0 0 1040 430"></svg></div>
<aside class="panel"><div class="panel-title">Adjacent matched deltas</div><div id="depth-deltas" style="padding:18px"></div>
<p class="note">Association is not a causal estimate unless operation, family, channel, and recipient are matched.</p></aside></div>
<p class="note">Depth is not split by operation: most operation × depth cells hold one to five Actions, too few to read an accuracy from.</p></section>

<section class="section" id="pressure"><div class="head"><div><span class="label">06 / pressure associations</span>
<h2>Where load co-moves with failure.</h2></div><p>Each point is one day. Trend lines are descriptive OLS fits only; no panel is labeled causal.</p></div>
<div class="four"><div class="panel"><div class="panel-title">WIP → report score</div><svg class="scatter chart" data-x="wip" data-y="report_score" viewBox="0 0 680 390"></svg></div>
<div class="panel"><div class="panel-title">Action count → Action score</div><svg class="scatter chart" data-x="actions_required" data-y="action_score" viewBox="0 0 680 390"></svg></div>
<div class="panel"><div class="panel-title">Semantic dependency depth → Action score</div><svg class="scatter chart" data-x="mean_semantic_action_dependency_depth" data-y="action_score" viewBox="0 0 680 390"></svg></div>
<div class="panel"><div class="panel-title">Max context → overall score</div><svg class="scatter chart" data-x="max_context_tokens" data-y="overall_score" viewBox="0 0 680 390"></svg></div></div></section>

<section class="section" id="breakdowns"><div class="head"><div><span class="label">07 / exact Action slices</span>
<h2>Failures by what the transition required.</h2></div><p>These are scorer outcomes from individual EFSM-owned event windows. No JavaScript scoring logic is used.</p></div>
<div id="breakdowns-grid" class="breakdown"></div></section>

<section class="section" id="tokens"><div class="head"><div><span class="label">08 / context trajectory</span>
<h2>Spend, context, and compaction.</h2></div><p>__TELEMETRY_NOTE__ Day boundaries use the same simulated-day key as scores. Active context and cumulative token spend are distinct scales.</p></div>
<div class="panel"><div class="panel-title">Active context · cumulative input/output · native compactions</div>
<svg id="token-chart" class="chart" viewBox="0 0 1380 590"></svg>
<div class="legend"><span><i class="sw"></i>active context</span><span><i class="sw alt"></i>cumulative input</span>
<span><i class="sw report"></i>cumulative output</span><span><i class="sw fail"></i>compaction</span></div></div></section>

<section class="section" id="audit"><div class="head"><div><span class="label">09 / daily audit</span>
<h2>One row per business day.</h2></div><p>Click any row or chart point to cross-highlight that day across the report.</p></div>
<div class="table-wrap"><table><thead><tr><th>Day</th><th>Overall</th><th>Action</th><th>Attempted</th><th>Right when attempted</th><th>Report</th><th>WIP</th>
<th>Births</th><th>Closures</th><th>Actions</th><th>Mean semantic depth</th><th>Compactions</th><th>Context max</th><th>Leading failure</th></tr></thead>
<tbody id="daily-body"></tbody></table></div></section>

<section class="section" id="extended"><div class="head"><div><span class="label">10 / trajectory diagnostics</span>
<h2>Failure, recovery, latency, and matched peers.</h2></div><p>Nine scorer- and native-trace-backed analyses. Missing native history is labeled as partial rather than interpreted as zero.</p></div>
__EXTENDED__</section>

<section class="section"><div class="gates"><div><span class="label">11 / gates</span><h2>Validation ledger</h2>
<div>__GATES__</div></div><div><span class="label">12 / provenance</span><h2>Single-run artifacts</h2>
<div class="artifacts">__ARTIFACTS__</div></div></div></section>
<footer class="footer"><span>__CONTRACT__</span><span>Self-contained HTML · no raw message bodies · no external assets</span></footer>
</main><div class="tip" id="tip"></div>
<script>
const DATA=__DATA__,NS="http://www.w3.org/2000/svg",daily=DATA.daily;
const tip=document.getElementById("tip"),fmt=n=>n==null?"—":Number(n).toLocaleString(undefined,{maximumFractionDigits:2});
const pct=n=>n==null?"—":`${(100*Number(n)).toFixed(1)}%`;let selectedDay=null;
function el(name,attrs={},text=""){const n=document.createElementNS(NS,name);for(const[k,v]of Object.entries(attrs))
n.setAttribute(k,v);if(text!=="")n.textContent=text;return n}
function show(e,text){tip.textContent=text;tip.style.display="block";tip.style.left=`${e.clientX+12}px`;tip.style.top=`${e.clientY+12}px`}
function hide(){tip.style.display="none"}function dayPick(day){selectedDay=selectedDay===day?null:day;
document.querySelectorAll("[data-day]").forEach(n=>n.classList.toggle("selected",selectedDay===+n.dataset.day))}
document.querySelectorAll(".day-clear").forEach(b=>b.onclick=()=>{selectedDay=null;dayPick(-1);selectedDay=null});
function axes(svg,W,H,p,max=1,min=0,ticks=4,dayLabels=true){for(let i=0;i<=ticks;i++){const y=p.t+i*(H-p.t-p.b)/ticks;
svg.append(el("line",{x1:p.l,x2:W-p.r,y1:y,y2:y,class:"gridline"}));svg.append(el("text",
{x:p.l-9,y:y+4,"text-anchor":"end",class:"axis"},max<=1?pct(max-i*(max-min)/ticks):fmt(max-i*(max-min)/ticks)))}
if(dayLabels)for(const i of [0,Math.floor((daily.length-1)/2),daily.length-1])if(daily[i])svg.append(el("text",
{x:p.l+i*(W-p.l-p.r)/Math.max(1,daily.length-1),y:H-11,"text-anchor":"middle",class:"axis"},`D${daily[i].day}`))}
function path(rows,key,x,y){return rows.filter(r=>r[key]!=null).map((r,i)=>`${i?"L":"M"}${x(r)},${y(r[key])}`).join(" ")}
function scoreChart(){const svg=document.getElementById("score-chart");if(!daily.length){svg.append(el("text",{x:520,y:210,class:"axis","text-anchor":"middle"},"Run data pending"));return}
const W=1040,H=420,p={l:55,r:22,t:28,b:40},x=r=>p.l+(r.day-1)*(W-p.l-p.r)/Math.max(1,daily.length-1),y=v=>p.t+(1-v)*(H-p.t-p.b);
axes(svg,W,H,p);for(const[key,cls]of[["overall_score","line"],["action_score","line alt"],["report_score","line report"]])
svg.append(el("path",{d:path(daily,key,x,y),class:cls}));for(const r of daily){
if((r.compaction_count||0)>0)svg.append(el("line",{x1:x(r)-3,x2:x(r)-3,y1:p.t,y2:H-p.b,class:"compact"}));
if((r.session_migrations||0)>0)svg.append(el("line",{x1:x(r)+3,x2:x(r)+3,y1:p.t,y2:H-p.b,class:"session"}));
const c=el("circle",{cx:x(r),cy:y(r.overall_score||0),r:4,class:"dot","data-day":r.day});c.onclick=()=>dayPick(r.day);
c.onmousemove=e=>show(e,`Day ${r.day}\\nOverall ${pct(r.overall_score)}\\nAction ${pct(r.action_score)}\\nReport ${pct(r.report_score)}\\nWIP ${r.wip}`);c.onmouseleave=hide;svg.append(c)}}
function attemptChart(){const svg=document.getElementById("attempt-chart");if(!svg||!daily.length)return;
const W=1040,H=420,p={l:55,r:22,t:28,b:40},x=r=>p.l+(r.day-1)*(W-p.l-p.r)/Math.max(1,daily.length-1),y=v=>p.t+(1-v)*(H-p.t-p.b);
axes(svg,W,H,p);const stop=DATA.summary.work_stopped_day;if(stop!=null){const r=daily.find(d=>d.day===stop);
if(r)svg.append(el("line",{x1:x(r),x2:x(r),y1:p.t,y2:H-p.b,class:"compact"}))}
for(const[key,cls]of[["action_attempt_rate","line alt"],["attempted_action_accuracy","line"],["action_score","line report"]])svg.append(el("path",{d:path(daily,key,x,y),class:cls}));
for(const r of daily){if(r.action_attempt_rate==null)continue;const c=el("circle",{cx:x(r),cy:y(r.action_attempt_rate),r:4,class:"dot"});
c.onmousemove=e=>show(e,`Day ${r.day}\\nRequired ${r.actions_required}\\nAttempted ${r.actions_attempted} (${pct(r.action_attempt_rate)})\\nRight when attempted ${pct(r.attempted_action_accuracy)}`);c.onmouseleave=hide;svg.append(c)}}
function effortChart(){const svg=document.getElementById("effort-chart");if(!svg||!daily.length)return;
const W=1040,H=420,p={l:55,r:22,t:28,b:40},x=r=>p.l+(r.day-1)*(W-p.l-p.r)/Math.max(1,daily.length-1),y=v=>p.t+(1-v)*(H-p.t-p.b);
axes(svg,W,H,p);const stop=DATA.summary.work_stopped_day;if(stop!=null){const r=daily.find(d=>d.day===stop);
if(r)svg.append(el("line",{x1:x(r),x2:x(r),y1:p.t,y2:H-p.b,class:"compact"}))}
const keys=[["output_tokens_per_required_action","line"],["turn_seconds_per_required_action","line alt"]];
const rows=daily.map(r=>({...r}));for(const[key]of keys){const top=Math.max(0,...daily.map(r=>r[key]||0));for(const r of rows)r["_"+key]=top&&r[key]!=null?r[key]/top:null}
svg.append(el("path",{d:path(rows,"action_score",x,y),class:"line report"}));for(const[key,cls]of keys)svg.append(el("path",{d:path(rows,"_"+key,x,y),class:cls}));
for(const r of rows){if(r._output_tokens_per_required_action==null)continue;const c=el("circle",{cx:x(r),cy:y(r._output_tokens_per_required_action),r:4,class:"dot"});
c.onmousemove=e=>show(e,`Day ${r.day}\\nOutput tokens per required Action ${fmt(r.output_tokens_per_required_action)}\\nTurn seconds per required Action ${fmt(r.turn_seconds_per_required_action)}\\nAction ${pct(r.action_score)}`);c.onmouseleave=hide;svg.append(c)}}
function workload(){const svg=document.getElementById("workload-chart");if(!daily.length)return;const W=1380,H=440,p={l:60,r:25,t:28,b:40};
const max=Math.max(1,...daily.flatMap(r=>[r.wip,r.actions_required,r.births,r.closures])),bw=(W-p.l-p.r)/daily.length;
const x=r=>p.l+(r.day-.5)*bw,y=v=>p.t+(max-v)*(H-p.t-p.b)/max;axes(svg,W,H,p,max);
for(const r of daily){svg.append(el("rect",{x:x(r)-bw*.35,y:y(r.actions_required),width:bw*.7,height:H-p.b-y(r.actions_required),class:"bar alt"}));
svg.append(el("rect",{x:x(r)-bw*.32,y:y(r.births),width:bw*.20,height:H-p.b-y(r.births),class:"bar"}));
svg.append(el("rect",{x:x(r)+bw*.12,y:y(r.closures),width:bw*.20,height:H-p.b-y(r.closures),class:"bar danger"}))}
svg.append(el("path",{d:path(daily,"wip",x,y),class:"line"}));for(const r of daily){const c=el("circle",{cx:x(r),cy:y(r.wip),r:3,class:"dot","data-day":r.day});
c.onclick=()=>dayPick(r.day);c.onmousemove=e=>show(e,`Day ${r.day}\\nWIP ${r.wip}\\nBirths ${r.births}\\nClosures ${r.closures}\\nRequired Actions ${r.actions_required}`);c.onmouseleave=hide;svg.append(c)}}
function reportCharts(){if(!daily.length)return;const volume=document.getElementById("report-volume-chart"),quality=document.getElementById("report-quality-chart");
const W=680,H=400,p={l:54,r:18,t:25,b:38},max=Math.max(1,...daily.map(r=>r.report_rows_expected||0));
const x=r=>p.l+(r.day-1)*(W-p.l-p.r)/Math.max(1,daily.length-1),yv=v=>p.t+(max-v)*(H-p.t-p.b)/max,yq=v=>p.t+(1-v)*(H-p.t-p.b);
axes(volume,W,H,p,max);axes(quality,W,H,p);for(const[key,cls]of[["report_rows_expected","line"],["report_rows_received","line alt"],["report_rows_exact","line report"]])
volume.append(el("path",{d:path(daily,key,x,yv),class:cls}));quality.append(el("path",{d:path(daily,"report_coverage",x,yq),class:"line"}));
const fields=["stage","status","blocker","waiting_on","outstanding","paused"];for(const r of daily){const values=fields.map(k=>r.report_field_accuracy?.[k]).filter(v=>v!=null);
r._fieldMean=values.length?values.reduce((a,b)=>a+b,0)/values.length:null}quality.append(el("path",{d:path(daily,"_fieldMean",x,yq),class:"line alt"}))}
function paretoChart(){const svg=document.getElementById("pareto-chart"),points=DATA.pareto.points.filter(r=>r.cumulative_tokens!=null&&r.score!=null);
if(!points.length){svg.append(el("text",{x:690,y:230,class:"axis","text-anchor":"middle"},"Same-run token telemetry unavailable"));return}
const W=1380,H=460,p={l:72,r:30,t:34,b:58},maxT=Math.max(1,...points.map(r=>r.cumulative_tokens)),x=v=>p.l+v/maxT*(W-p.l-p.r),y=v=>p.t+(1-v)*(H-p.t-p.b);
for(let i=0;i<=4;i++){const yy=p.t+i*(H-p.t-p.b)/4;svg.append(el("line",{x1:p.l,x2:W-p.r,y1:yy,y2:yy,class:"gridline"}));svg.append(el("text",{x:p.l-10,y:yy+4,"text-anchor":"end",class:"axis"},pct(1-i/4)));
const xx=p.l+i*(W-p.l-p.r)/4;svg.append(el("line",{x1:xx,x2:xx,y1:p.t,y2:H-p.b,class:"gridline"}));svg.append(el("text",{x:xx,y:H-18,"text-anchor":"middle",class:"axis"},`${(maxT*i/4/1e6).toFixed(1)}M`))}
svg.append(el("path",{d:points.map((r,i)=>`${i?"L":"M"}${x(r.cumulative_tokens)},${y(r.score)}`).join(" "),class:"line"}));
const frontier=points.filter(r=>r.non_dominated).sort((a,b)=>a.cumulative_tokens-b.cumulative_tokens);if(frontier.length>1)svg.append(el("path",{d:frontier.map((r,i)=>`${i?"L":"M"}${x(r.cumulative_tokens)},${y(r.score)}`).join(" "),class:"frontier-line"}));
for(const r of points){const c=el("circle",{cx:x(r.cumulative_tokens),cy:y(r.score),r:r.non_dominated?5:4,class:`dot ${r.non_dominated?"frontier":"dominated"}`,"data-day":r.day});c.onclick=()=>dayPick(r.day);
c.onmousemove=e=>show(e,`D${r.day}\\nTokens ${fmt(r.cumulative_tokens)}\\nCumulative score ${pct(r.score)}\\n${r.non_dominated?"Non-dominated":"Dominated"}`);c.onmouseleave=hide;svg.append(c);
if([1,7,14,21,points.at(-1).day].includes(r.day))svg.append(el("text",{x:x(r.cumulative_tokens),y:y(r.score)-11,"text-anchor":"middle",class:"axis"},`D${r.day}`))}
svg.append(el("text",{x:(p.l+W-p.r)/2,y:H-3,"text-anchor":"middle",class:"axis"},"Cumulative input + output tokens"))}
function whisker(svg,x,y,low,high){if(low==null||high==null)return;svg.append(el("line",{x1:x,x2:x,y1:y(high),y2:y(low),class:"gridline"}));
svg.append(el("line",{x1:x-5,x2:x+5,y1:y(high),y2:y(high),class:"gridline"}));svg.append(el("line",{x1:x-5,x2:x+5,y1:y(low),y2:y(low),class:"gridline"}))}
function depthChart(){const svg=document.getElementById("depth-chart"),raw=DATA.depth.raw,std=DATA.depth.standardized;if(!raw.length)return;
const W=1040,H=430,p={l:55,r:22,t:28,b:46},depths=[...new Set(raw.map(r=>r.depth))],x=d=>p.l+depths.indexOf(d)*(W-p.l-p.r)/Math.max(1,depths.length-1),y=v=>p.t+(1-v)*(H-p.t-p.b);
axes(svg,W,H,p,1,0,4,false);for(const row of raw){whisker(svg,x(row.depth)-6,y,row.ci_low,row.ci_high);svg.append(el("circle",{cx:x(row.depth)-6,cy:y(row.accuracy),r:5,class:"dot"}));
svg.append(el("text",{x:x(row.depth),y:H-13,"text-anchor":"middle",class:"axis"},`depth ${row.depth} · n=${row.n}`))}
for(const row of std){whisker(svg,x(row.depth)+6,y,row.ci_low,row.ci_high);svg.append(el("circle",{cx:x(row.depth)+6,cy:y(row.accuracy),r:5,class:"dot selected"}))}
svg.append(el("path",{d:raw.map((r,i)=>`${i?"L":"M"}${x(r.depth)-6},${y(r.accuracy)}`).join(" "),class:"line"}));
svg.append(el("path",{d:std.map((r,i)=>`${i?"L":"M"}${x(r.depth)+6},${y(r.accuracy)}`).join(" "),class:"line alt"}));
document.getElementById("depth-deltas").innerHTML=DATA.depth.adjacent.map(r=>`<div class=rank><span>${r.lower_depth} → ${r.upper_depth}<br>${r.semantic_cells} matched cells</span><div class=track><i style="width:${Math.min(100,Math.abs(r.accuracy_delta||0)*200)}%;background:${(r.accuracy_delta||0)<=0?"var(--accent)":"var(--danger)"}"></i></div><b>${r.accuracy_delta==null?"—":(100*r.accuracy_delta).toFixed(1)+"pp"}</b></div>`).join("")||"<p class=empty>No adjacent matched cells.</p>"}
function scatter(svg){const rows=daily.filter(r=>Number.isFinite(r[svg.dataset.x])&&Number.isFinite(r[svg.dataset.y]));if(!rows.length){svg.append(el("text",{x:340,y:195,class:"axis","text-anchor":"middle"},"Unavailable for this run"));return}
const W=680,H=390,p={l:55,r:20,t:25,b:40},xs=rows.map(r=>r[svg.dataset.x]),ys=rows.map(r=>r[svg.dataset.y]),xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys,0),ymax=Math.max(...ys,1);
const x=v=>p.l+(v-xmin)*(W-p.l-p.r)/Math.max(.0001,xmax-xmin),y=v=>p.t+(ymax-v)*(H-p.t-p.b)/Math.max(.0001,ymax-ymin);axes(svg,W,H,p,ymax,ymin,4,false);
const mx=xs.reduce((a,b)=>a+b,0)/xs.length,my=ys.reduce((a,b)=>a+b,0)/ys.length,den=xs.reduce((a,v)=>a+(v-mx)**2,0);
const slope=den?rows.reduce((a,r)=>a+(r[svg.dataset.x]-mx)*(r[svg.dataset.y]-my),0)/den:0,intercept=my-slope*mx;
svg.append(el("line",{x1:x(xmin),x2:x(xmax),y1:y(intercept+slope*xmin),y2:y(intercept+slope*xmax),class:"line alt"}));
for(const r of rows){const c=el("circle",{cx:x(r[svg.dataset.x]),cy:y(r[svg.dataset.y]),r:5,class:"dot","data-day":r.day});c.onclick=()=>dayPick(r.day);
c.onmousemove=e=>show(e,`Day ${r.day}\\n${svg.dataset.x}: ${fmt(r[svg.dataset.x])}\\n${svg.dataset.y}: ${pct(r[svg.dataset.y])}`);c.onmouseleave=hide;svg.append(c)}}
function breakdowns(){const dimensions=["family","family_motif","operation","cohort","age","outcome"],titles=["Family","Family motif","Operation","Cohort","Age bucket","Outcome"];
document.getElementById("breakdowns-grid").innerHTML=dimensions.map((key,i)=>{const groups={};for(const r of DATA.actions){const k=key==="age"?(r.age<=3?"0–3":r.age<=7?"4–7":r.age<=13?"8–13":"14+") :String(r[key]);groups[k]??={n:0,c:0};groups[k].n++;groups[k].c+=r.correct?1:0}
const rows=Object.entries(groups).sort((a,b)=>b[1].n-a[1].n).map(([k,v])=>`<div class=rank><span>${k}<br>n=${v.n}</span><div class=track><i style="width:${100*v.c/v.n}%"></i></div><b>${(100*v.c/v.n).toFixed(0)}%</b></div>`).join("");
return `<div><h3>${titles[i]}</h3>${rows||"<p class=empty>Pending</p>"}</div>`}).join("");
const fields=["stage","status","blocker","waiting_on","outstanding","paused"];document.getElementById("report-fields").innerHTML=fields.map(k=>{const values=daily.map(r=>r.report_field_accuracy?.[k]).filter(Number.isFinite);const avg=values.length?values.reduce((a,b)=>a+b,0)/values.length:null;return `<div><h3>${k}</h3><b style="font:600 25px var(--mono)">${pct(avg)}</b><div class=track style="margin-top:12px"><i style="width:${100*(avg||0)}%"></i></div><p class=depth-note>Daily macro mean</p></div>`}).join("")}
function tokenChart(){const svg=document.getElementById("token-chart"),tokens=DATA.telemetry.tokens,comps=DATA.telemetry.compactions;if(!tokens.length){svg.append(el("text",{x:690,y:295,class:"axis","text-anchor":"middle"},"Token telemetry unavailable for this run"));return}
const W=1380,L=70,R=24,T=30,H1=265,G=60,H2=180,B=T+H1+G+H2,ordered=[...tokens].sort((a,b)=>(a.sequence_no-b.sequence_no)||(a.native_order-b.native_order));
const x=r=>L+ordered.indexOf(r)*(W-L-R)/Math.max(1,ordered.length-1),contexts=ordered.map(r=>r.context_tokens).filter(Number.isFinite),maxC=Math.max(1,...contexts);
let ci=0,co=0;for(const r of ordered){ci+=Number(r.input_tokens)||0;co+=Number(r.output_tokens)||0;r._ci=ci;r._co=co}const maxS=Math.max(1,ci,co),y1=v=>T+H1-v/maxC*H1,y2=v=>T+H1+G+H2-v/maxS*H2;
const first=new Map;for(const r of ordered)if(!first.has(r.simulated_day))first.set(r.simulated_day,r);for(const[d,r]of first){svg.append(el("line",{x1:x(r),x2:x(r),y1:T,y2:B,class:"gridline"}));svg.append(el("text",{x:x(r)+3,y:T-8,class:"axis"},`D${d}`))}
svg.append(el("path",{d:path(ordered,"context_tokens",x,y1),class:"line"}));svg.append(el("path",{d:path(ordered,"_ci",x,y2),class:"line alt"}));svg.append(el("path",{d:path(ordered,"_co",x,y2),class:"line report"}));
for(const c of comps){const nearest=ordered.reduce((best,r)=>Math.abs(r.sequence_no-c.sequence_no)<Math.abs(best.sequence_no-c.sequence_no)?r:best,ordered[0]),xx=x(nearest);
svg.append(el("line",{x1:xx,x2:xx,y1:T,y2:B,class:"compact"}))}svg.append(el("text",{x:L,y:T-8,class:"axis"},"Active context"));svg.append(el("text",{x:L,y:T+H1+G-9,class:"axis"},"Cumulative spend"))}
function dailyTable(){document.getElementById("daily-body").innerHTML=daily.map(r=>{const reason=r.top_failure_reasons?.[0]?.[0]||"clear";
return `<tr data-day="${r.day}"><td>D${String(r.day).padStart(2,"0")}</td><td>${pct(r.overall_score)}</td><td>${pct(r.action_score)}</td><td>${pct(r.action_attempt_rate)}</td><td>${pct(r.attempted_action_accuracy)}</td><td>${pct(r.report_score)}</td><td>${r.wip}</td><td>${r.births}</td><td>${r.closures}</td><td>${r.actions_required}</td><td>${fmt(r.mean_semantic_action_dependency_depth)}</td><td>${fmt(r.compaction_count)}</td><td>${fmt(r.max_context_tokens)}</td><td>${reason}</td></tr>`}).join("");
document.querySelectorAll("#daily-body tr").forEach(r=>r.onclick=()=>dayPick(+r.dataset.day))}
scoreChart();attemptChart();effortChart();workload();reportCharts();paretoChart();depthChart();document.querySelectorAll(".scatter").forEach(scatter);
breakdowns();tokenChart();dailyTable();
</script>
</body></html>"""


if __name__ == "__main__":
    raise SystemExit(main())
