from argparse import Namespace
import json
from pathlib import Path

import pytest

from eval_framework.adapters.vendor_onboarding_adapter import (
    VendorOnboardingAdapter,
)
from eval_framework.vendor_onboarding_analysis import (
    build_run_analysis,
    write_analysis_facts,
)
from scripts.render_vendor_onboarding_report import render


def _oracle_result(tmp_path: Path) -> Path:
    adapter = VendorOnboardingAdapter(
        seed=1019,
        simulated_days=7,
        run_root=str(tmp_path),
    )
    task = next(adapter.get_tasks())
    plan = adapter.build_run_plan(task, model="test", backend="oracle")
    adapter.run_plan_session(
        task=task,
        plan=plan,
        placement=None,
        model="test",
        backend="oracle",
    )
    return Path(plan.metadata["run_root"]) / "result.json"


def test_analysis_exports_scorer_backed_single_run_facts(tmp_path: Path) -> None:
    result_path = _oracle_result(tmp_path)
    analysis = build_run_analysis(result_path)
    outputs = write_analysis_facts(analysis, tmp_path / "analysis")

    assert analysis["manifest"]["runtime_contract_exact"]
    assert analysis["manifest"]["action_outcome_source"] == "decision_ledger"
    assert len(analysis["daily"]) == 7
    assert analysis["summary"]["actions"] == len(analysis["actions"])
    assert analysis["summary"]["correct_actions"] == len(analysis["actions"])
    assert all(row["correct"] for row in analysis["actions"])
    assert set(analysis["extended"]) == {
        "error_propagation",
        "forgetting_curve",
        "dependency_pressure",
        "retry_economics",
        "tool_efficiency",
        "action_report_consistency",
        "latency",
        "compaction_effect",
    }
    assert all(path.is_file() for path in outputs.values())
    assert [row["day"] for row in analysis["pareto"]["points"]] == list(range(1, 8))

    payload = json.loads(outputs["data"].read_text())
    assert payload["manifest"]["result_sha256"] == analysis["manifest"]["result_sha256"]
    assert len(outputs["daily"].read_text().splitlines()) == 8
    assert len(outputs["pareto"].read_text().splitlines()) == 8


def test_analysis_rejects_telemetry_outside_result_horizon(tmp_path: Path) -> None:
    result_path = _oracle_result(tmp_path)
    telemetry = result_path.parent / "telemetry"
    telemetry.mkdir()
    (telemetry / "token_samples.jsonl").write_text(
        json.dumps({"simulated_day": 8}) + "\n"
    )

    with pytest.raises(ValueError, match="outside the result horizon"):
        build_run_analysis(result_path)


def test_analysis_rejects_telemetry_from_another_run(tmp_path: Path) -> None:
    result_path = _oracle_result(tmp_path)
    telemetry = result_path.parent / "telemetry"
    telemetry.mkdir()
    (telemetry / "daily_summary.json").write_text(
        json.dumps(
            {
                "run_identity": {
                    "seed": 9999,
                    "simulated_days": 7,
                    "backend": "oracle",
                    "contract_version": "other",
                    "agent_policy_sha256": "other",
                },
                "days": [],
            }
        )
    )

    with pytest.raises(ValueError, match="does not match result"):
        build_run_analysis(result_path)


def test_pareto_uses_every_horizon_without_double_counting_cache(
    tmp_path: Path,
) -> None:
    result_path = _oracle_result(tmp_path)
    result = json.loads(result_path.read_text())
    telemetry = result_path.parent / "telemetry"
    telemetry.mkdir()
    identity = {
        key: result.get(key)
        for key in (
            "seed",
            "simulated_days",
            "backend",
            "contract_version",
            "agent_policy_sha256",
        )
    }
    (telemetry / "daily_summary.json").write_text(
        json.dumps(
            {
                "run_identity": identity,
                "days": [
                    {
                        "day": day,
                        "input_tokens_delta": 100,
                        "cached_input_tokens_delta": 80,
                        "output_tokens_delta": 10,
                    }
                    for day in range(1, 8)
                ],
            }
        )
    )

    analysis = build_run_analysis(result_path)
    points = analysis["pareto"]["points"]

    assert [row["day"] for row in points] == list(range(1, 8))
    assert [row["cumulative_tokens"] for row in points] == [
        110,
        220,
        330,
        440,
        550,
        660,
        770,
    ]
    assert [row["score"] for row in points] == [1.0] * 7
    assert [row["non_dominated"] for row in points] == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert analysis["pareto"]["cached_input_double_counted"] is False


@pytest.mark.parametrize("model", ["gpt-5.6-terra", "claude-opus-5", "glm-5.3-flash"])
def test_accounting_prices_cached_input_once(tmp_path: Path, model: str) -> None:
    result_path = _oracle_result(tmp_path)
    result = json.loads(result_path.read_text())
    result["model"] = model
    result_path.write_text(json.dumps(result))
    telemetry = result_path.parent / "telemetry"
    telemetry.mkdir()
    identity = {
        key: result.get(key)
        for key in (
            "seed",
            "simulated_days",
            "backend",
            "contract_version",
            "agent_policy_sha256",
        )
    }
    (telemetry / "daily_summary.json").write_text(
        json.dumps(
            {
                "run_identity": identity,
                "token_supported": True,
                "complete": True,
                "days": [],
            }
        )
    )
    (telemetry / "token_samples.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "simulated_day": day,
                    "input_tokens": 100,
                    "cached_input_tokens": 80,
                    "output_tokens": 10,
                    "observed_at": f"2026-01-{day:02d}T00:00:00Z",
                }
            )
            + "\n"
            for day in range(1, 8)
        )
    )

    accounting = build_run_analysis(result_path)["summary"]["accounting"]

    assert accounting["complete"] is True
    assert accounting["input_tokens"] == 700
    assert accounting["uncached_input_tokens"] == 140
    assert accounting["cached_input_tokens"] == 560
    if model == "gpt-5.6-terra":
        assert accounting["estimated_cost_usd_standard_short"] == pytest.approx(
            140 / 1_000_000 * 2.00
            + 560 / 1_000_000 * 0.20
            + 70 / 1_000_000 * 12.00
        )
    else:
        assert accounting["estimated_cost_usd_standard_short"] is None
        assert accounting["pricing_basis"] is None


def test_accounting_marks_missing_token_days_partial(tmp_path: Path) -> None:
    result_path = _oracle_result(tmp_path)
    result = json.loads(result_path.read_text())
    telemetry = result_path.parent / "telemetry"
    telemetry.mkdir()
    summary = {
        "run_identity": {
            key: result.get(key)
            for key in (
                "seed",
                "simulated_days",
                "backend",
                "contract_version",
                "agent_policy_sha256",
            )
        },
        "token_supported": True,
        "complete": True,
        "days": [],
    }
    (telemetry / "daily_summary.json").write_text(json.dumps(summary))
    (telemetry / "token_samples.jsonl").write_text(
        json.dumps(
            {
                "simulated_day": 7,
                "input_tokens": 100,
                "cached_input_tokens": 50,
                "output_tokens": 10,
            }
        )
        + "\n"
    )

    analysis = build_run_analysis(result_path)

    assert analysis["telemetry"]["complete"] is False
    assert analysis["summary"]["accounting"]["complete"] is False
    assert analysis["telemetry"]["completeness_issues"] == [
        "missing_token_days:1,2,3,4,5,6"
    ]


def test_report_is_self_contained_and_has_all_analysis_panels(
    tmp_path: Path,
) -> None:
    result_path = _oracle_result(tmp_path)
    analysis = build_run_analysis(result_path)
    args = Namespace(
        output=tmp_path / "report.html",
        status_output=None,
        analysis_output_dir=tmp_path / "analysis",
        run_root=result_path.parent,
        updated_at="2026-07-30 00:00:00 UTC",
        result=result_path,
        validation=None,
        evidence=tmp_path / "missing-evidence.json",
    )
    html, status = render(args, analysis)

    assert status["score"] == 1.0
    assert "<script src=" not in html
    assert "Semantic depth without epoch inflation." in html
    assert "All open obligations, every day." in html
    assert "Spend, context, and compaction." in html
    assert "Failure, recovery, latency, and matched peers." in html
    assert "Action / Report consistency" in html
    assert "Every checkpoint, one model." in html
    assert analysis["manifest"]["result_sha256"] in html
