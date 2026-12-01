"""Extended trajectory diagnostics for Vendor Onboarding reports."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean
from typing import Any

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.pricing import resolve_pricing


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(bool(row.get("correct")) for row in rows)
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else None,
    }


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _error_propagation(actions: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in actions:
        groups[str(row["obligation_id"])].append(row)
    episodes: list[dict[str, Any]] = []
    obligations_with_error = 0
    recovered_obligations = 0
    for obligation, rows in groups.items():
        rows.sort(key=lambda row: (int(row["day"]), str(row["source_event_id"])))
        if all(row["correct"] for row in rows):
            continue
        obligations_with_error += 1
        first_error = next(index for index, row in enumerate(rows) if not row["correct"])
        if any(row["correct"] for row in rows[first_error + 1 :]):
            recovered_obligations += 1
        start = None
        for index, row in enumerate((*rows, {"correct": True, "day": rows[-1]["day"]})):
            if not row["correct"] and start is None:
                start = index
            if row["correct"] and start is not None:
                chunk = rows[start:index]
                episodes.append(
                    {
                        "obligation_id": obligation,
                        "start_day": int(chunk[0]["day"]),
                        "end_day": int(chunk[-1]["day"]),
                        "decision_length": len(chunk),
                        "day_span": int(chunk[-1]["day"]) - int(chunk[0]["day"]) + 1,
                        "recovered": index < len(rows),
                    }
                )
                start = None
    lengths = [int(row["decision_length"]) for row in episodes]
    longest = sorted(episodes, key=lambda row: row["decision_length"], reverse=True)[:10]
    return {
        "obligations": len(groups),
        "obligations_with_error": obligations_with_error,
        "obligation_recovery_rate": (
            recovered_obligations / obligations_with_error
            if obligations_with_error
            else None
        ),
        "episodes": len(episodes),
        "recovered_episodes": sum(bool(row["recovered"]) for row in episodes),
        "mean_error_episode_decisions": mean(lengths) if lengths else None,
        "p90_error_episode_decisions": _quantile([float(v) for v in lengths], 0.9),
        "max_error_episode_decisions": max(lengths, default=0),
        "longest_episodes": longest,
    }


def _forgetting(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bins = (("0–1d", 0, 1), ("2–3d", 2, 3), ("4–7d", 4, 7), ("8–14d", 8, 14), ("15d+", 15, 10**9))
    output = []
    for label, lower, upper in bins:
        rows = [
            row
            for row in actions
            if row.get("semantic_history_span_days") is not None
            and lower <= int(row["semantic_history_span_days"]) <= upper
        ]
        output.append({"history_span": label, **_summary(rows)})
    return output


def _dependency_pressure(actions: list[dict[str, Any]]) -> dict[str, Any]:
    by_join: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_span: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in actions:
        join = row.get("semantic_join_width")
        span = row.get("semantic_history_span_days")
        if join is not None:
            by_join[int(join)].append(row)
        if span is not None:
            value = int(span)
            label = "0–1d" if value <= 1 else "2–3d" if value <= 3 else "4–7d" if value <= 7 else "8d+"
            by_span[label].append(row)
    return {
        "by_join_width": [
            {"join_width": key, **_summary(rows)} for key, rows in sorted(by_join.items())
        ],
        "by_history_span": [
            {"history_span": key, **_summary(rows)} for key, rows in by_span.items()
        ],
    }


def _retry_economics(
    result: dict[str, Any],
    tokens: list[dict[str, Any]],
    *,
    telemetry_complete: bool,
) -> dict[str, Any]:
    attempts = list(result.get("report_attempts") or ())
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in attempts:
        groups[(int(row["day"]), str(row["event_id"]))].append(row)
    retried = [sorted(rows, key=lambda row: int(row["attempt"])) for rows in groups.values() if len(rows) > 1]
    coverage_gains = []
    row_gains = []
    recovered = 0
    for rows in retried:
        first = rows[0]
        selected = next((row for row in rows if row.get("selected")), rows[-1])
        coverage_gains.append(int(selected.get("obligations_covered") or 0) - int(first.get("obligations_covered") or 0))
        row_gains.append(int(selected.get("row_count") or 0) - int(first.get("row_count") or 0))
        recovered += bool(selected.get("structurally_complete")) and not bool(first.get("structurally_complete"))
    retry_rows = [row for rows in retried for row in rows[1:]]
    retry_tokens = [row for row in tokens if str(row.get("phase") or "").startswith("report_retry")]
    input_tokens = sum(int(row.get("input_tokens") or 0) for row in retry_tokens)
    cached = sum(int(row.get("cached_input_tokens") or 0) for row in retry_tokens)
    output = sum(int(row.get("output_tokens") or 0) for row in retry_tokens)
    pricing = resolve_pricing(result.get("model"))
    return {
        "reports_retried": len(retried),
        "retry_attempts": len(retry_rows),
        "structurally_recovered": recovered,
        "recovery_rate": recovered / len(retried) if retried else None,
        "mean_coverage_gain": mean(coverage_gains) if coverage_gains else None,
        "mean_row_gain": mean(row_gains) if row_gains else None,
        "runtime_seconds": sum(float(row.get("runtime_s") or 0) for row in retry_rows),
        "token_samples": len(retry_tokens),
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "output_tokens": output,
        "estimated_cost_usd": (
            pricing.estimate(
                uncached_input_tokens=max(0, input_tokens - cached),
                cached_input_tokens=cached,
                output_tokens=output,
            )
            if pricing else None
        ),
        "telemetry_complete": telemetry_complete,
    }


def _tool_efficiency(run_root: Path, backend: str, result: dict[str, Any]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    failures = 0
    observed = 0
    runtime_root = run_root.parent / ".agent_runtime" / run_root.name
    if backend == "hermes":
        paths = list(runtime_root.glob("hermes/*/home/terminal-trace.jsonl"))
        for path in paths:
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                observed += 1
                command = " ".join(str(v) for v in row.get("argv") or ())
                name = "mail" if "himalaya" in command else "shell"
                counts[name] += 1
                failures += int(row.get("returncode") or 0) != 0
        coverage = "full native terminal traces across persisted runtimes"
    elif backend == "codex":
        paths = list(runtime_root.glob("codex/*/home/sessions/**/*.jsonl"))
        for path in paths:
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if '"type":"response_item"' not in line:
                    continue
                try:
                    payload = json.loads(line).get("payload") or {}
                except ValueError:
                    continue
                if payload.get("type") in {"function_call", "custom_tool_call"}:
                    observed += 1
                    counts[str(payload.get("name") or payload.get("type"))] += 1
        coverage = "full persisted Codex session JSONL"
    elif backend == "claude":
        paths = list(runtime_root.glob("claude/*/home/projects/**/*.jsonl"))
        for path in paths:
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                message = row.get("message") or {}
                for block in message.get("content") or ():
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        observed += 1
                        counts[str(block.get("name") or "tool_use")] += 1
        coverage = "full persisted Claude transcript"
    else:
        databases = list(run_root.glob("openclaw_runtime/**/*.sqlite"))
        for database in databases:
            try:
                connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
                rows = connection.execute("select event_json from transcript_events").fetchall()
                connection.close()
            except sqlite3.Error:
                continue
            for (raw,) in rows:
                try:
                    event = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                message = event.get("message") or {}
                for block in message.get("content") or () if isinstance(message.get("content"), list) else ():
                    if isinstance(block, dict) and block.get("type") in {"toolCall", "tool_use"}:
                        observed += 1
                        counts[str(block.get("name") or "tool") ] += 1
        coverage = "partial native transcript (D25–D28 after restart)"
    correct = sum(bool(row.get("correct")) for row in result.get("decision_ledger") or ())
    return {
        "observed_tool_calls": observed,
        "failed_tool_calls": failures,
        "failure_rate": failures / observed if observed else None,
        "calls_per_correct_action": observed / correct if correct else None,
        "top_tools": [{"tool": key, "count": value} for key, value in counts.most_common(12)],
        "coverage": coverage,
    }


def _consistency(result: dict[str, Any], actions: list[dict[str, Any]]) -> dict[str, Any]:
    report_losses: dict[tuple[int, str], int] = Counter(
        (int(row["day"]), str(row["obligation_id"]))
        for row in result.get("lost_credit") or ()
        if row.get("axis") == "report"
    )
    report_rows = {
        (int(day), str(row["obligation_id"]))
        for day, submission in (result.get("submissions") or {}).items()
        for row in submission.get("report_rows") or ()
    }
    cells = Counter()
    for row in actions:
        key = (int(row["day"]), str(row["obligation_id"]))
        if key not in report_rows and key not in report_losses:
            continue
        report_exact = key in report_rows and report_losses.get(key, 0) == 0
        cells[(bool(row["correct"]), report_exact)] += 1
    total = sum(cells.values())
    agree = cells[(True, True)] + cells[(False, False)]
    return {
        "n": total,
        "agreement_rate": agree / total if total else None,
        "action_correct_report_exact": cells[(True, True)],
        "action_correct_report_wrong": cells[(True, False)],
        "action_wrong_report_exact": cells[(False, True)],
        "action_wrong_report_wrong": cells[(False, False)],
        "definition": "same-day obligation: scorer-backed Action correctness vs loss-free submitted Report row",
    }


def _latency(result: dict[str, Any]) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    retry: list[float] = []
    for row in result.get("provider_health") or ():
        value = row.get("runtime_s")
        if value is None:
            continue
        groups[str(row.get("event_class") or "unknown")].append(float(value))
        if int(row.get("attempt") or 0) > 0:
            retry.append(float(value))
    def summarize(label: str, values: list[float]) -> dict[str, Any]:
        return {"class": label, "n": len(values), "mean_s": mean(values) if values else None, "p50_s": _quantile(values, .5), "p90_s": _quantile(values, .9), "p95_s": _quantile(values, .95), "total_s": sum(values)}
    return {
        "by_event_class": [summarize(label, values) for label, values in sorted(groups.items())],
        "report_retries": summarize("report_retry", retry),
        "total_active_seconds": sum(sum(values) for values in groups.values()),
    }


def _compaction_effect(daily: list[dict[str, Any]], compactions: list[dict[str, Any]]) -> dict[str, Any]:
    days = sorted({int(row.get("simulated_day") or row.get("day") or 0) for row in compactions if int(row.get("simulated_day") or row.get("day") or 0) > 0})
    by_day = {int(row["day"]): row for row in daily}
    pairs = []
    for day in days:
        before = [by_day[d]["overall_score"] for d in (day - 2, day - 1) if d in by_day and by_day[d].get("overall_score") is not None]
        after = [by_day[d]["overall_score"] for d in (day, day + 1) if d in by_day and by_day[d].get("overall_score") is not None]
        if before and after:
            pairs.append({"day": day, "before_score": mean(before), "after_score": mean(after), "delta": mean(after) - mean(before)})
    return {
        "compaction_events": len(compactions),
        "compaction_days": days,
        "comparable_windows": len(pairs),
        "mean_score_delta_after": mean(row["delta"] for row in pairs) if pairs else None,
        "windows": pairs,
        "causal": False,
        "definition": "mean D-2..D-1 score vs D..D+1 around days with native compaction",
    }


def build_extended_analysis(run_root: Path, analysis: dict[str, Any]) -> dict[str, Any]:
    result = json.loads((run_root / "result.json").read_text(encoding="utf-8"))
    actions = list(analysis.get("actions") or ())
    telemetry = analysis.get("telemetry") or {}
    backend = str(analysis.get("manifest", {}).get("backend") or result.get("backend") or "")
    return {
        "error_propagation": _error_propagation(actions),
        "forgetting_curve": _forgetting(actions),
        "dependency_pressure": _dependency_pressure(actions),
        "retry_economics": _retry_economics(
            result,
            list(telemetry.get("tokens") or ()),
            telemetry_complete=bool(telemetry.get("complete")),
        ),
        "tool_efficiency": _tool_efficiency(run_root, backend, result),
        "action_report_consistency": _consistency(result, actions),
        "latency": _latency(result),
        "compaction_effect": {
            **_compaction_effect(
                list(analysis.get("daily") or ()),
                list(telemetry.get("compactions") or ()),
            ),
            "telemetry_complete": bool(telemetry.get("complete")),
        },
    }


def attach_paired_comparisons(analyses: dict[str, dict[str, Any]]) -> None:
    maps = {
        backend: {str(row["source_event_id"]): bool(row["correct"]) for row in analysis.get("actions") or ()}
        for backend, analysis in analyses.items()
    }
    for backend, analysis in analyses.items():
        own = maps[backend]
        peers = []
        for other, theirs in maps.items():
            if other == backend:
                continue
            common = sorted(set(own) & set(theirs))
            wins = sum(own[key] and not theirs[key] for key in common)
            losses = sum(theirs[key] and not own[key] for key in common)
            both_correct = sum(own[key] and theirs[key] for key in common)
            both_wrong = len(common) - wins - losses - both_correct
            peers.append({"peer": other, "n": len(common), "wins": wins, "losses": losses, "both_correct": both_correct, "both_wrong": both_wrong, "net_wins": wins - losses})
        unique = sum(value and all(not maps[other].get(key, False) for other in maps if other != backend) for key, value in own.items())
        analysis.setdefault("extended", {})["paired_comparison"] = {
            "peers": sorted(peers, key=lambda row: row["peer"]),
            "unique_correct": unique,
            "definition": "matched source_event_id on the identical seed; win means this backend correct and peer wrong",
        }
