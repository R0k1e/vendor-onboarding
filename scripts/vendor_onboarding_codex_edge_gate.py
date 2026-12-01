"""Run one fresh Codex reasoning turn for every EFSM atomic edge.

Codex reaches its model through the benchmark inference gateway (start it with
``VENDOR_MODEL=<model> bash scripts/inference_gateway.sh start``); the gateway URL
and token are read from ``--gateway-url``/``--gateway-token``, the
``VENDOR_GATEWAY_URL``/``VENDOR_GATEWAY_TOKEN`` environment, or the descriptor the
launcher writes.

The agent receives only the public policy, a family name, and a visible event
prefix/current event.  The expected transition result is kept in the runner,
never copied into a case workdir.  This is intentionally a semantic edge gate,
not a normal vendor-onboarding mailbox run: the question is whether a fresh
agent can reconstruct the Action and post-event report from the visible prefix.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
from typing import Any

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.edge_cases import (
    EdgeCase,
    _event_payload,
    expected_payload,
    generate_edge_cases,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    parse_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionOperation,
    Channel,
    FactSubject,
    RecipientClass,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = REPO_ROOT / "skills" / "vendor-onboarding"


# Every enum below is derived from the runtime's closed vocabulary rather than copied.
# A hand-written copy silently forbids any newly added member: the model then cannot emit
# the correct answer at all, and the resulting mismatch looks like a reasoning failure.
OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "action": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "channel": {"enum": [item.value for item in Channel]},
                        "recipient": {
                            "enum": [
                                item.value
                                for item in RecipientClass
                                if item is not RecipientClass.NONE
                            ]
                        },
                        "subject": {
                            "enum": [
                                None,
                                "none",
                                *(item.value for item in FactSubject),
                            ]
                        },
                        "operation": {
                            "enum": [item.value for item in ActionOperation]
                        },
                        "revision": {"type": ["integer", "null"]},
                        "epoch": {"type": ["integer", "null"]},
                    },
                    "required": [
                        "channel",
                        "recipient",
                        "subject",
                        "operation",
                        "revision",
                        "epoch",
                    ],
                },
            ]
        },
        "report_line": {"type": ["string", "null"]},
        "reasoning_summary": {"type": "string"},
    },
    "required": ["action", "report_line", "reasoning_summary"],
}


def _case_prompt(case: EdgeCase) -> str:
    return f"""You are solving one isolated vendor-onboarding reasoning case.

Read and follow the complete policy at skills/vendor-onboarding/SKILL.md.
The case is synthetic but uses the same public event vocabulary and business rules.
The obligation id for this case is OBL-EDGE and the vendor id is V-EDGE. Do not use
or infer hidden runtime state, edge ids, registers, guard names, or an expected answer.

Reconstruct the business state from the complete visible event history, then apply the
current event. Determine the one Action required in the current turn, if any, and the
post-event Report row for OBL-EDGE, if the obligation remains open. Put that one exact,
production-format row from the policy in `report_line`; do not translate it into a JSON
report object. For an event that resolves the obligation, report_line must be null. For an
event with no Action, action must be null. Return only the requested JSON object;
reasoning_summary should briefly state
which visible facts determined the decision, without inventing hidden facts.

Family: {case.family_id}

VISIBLE EVENT HISTORY (oldest first):
{json.dumps([_event_payload(event) for event in case.visible_prefix], indent=2)}

CURRENT EVENT:
{json.dumps(_event_payload(case.current_event), indent=2)}
"""


def _gateway(url: str | None, token: str | None) -> tuple[str, str]:
    url = url or os.environ.get("VENDOR_GATEWAY_URL")
    token = token or os.environ.get("VENDOR_GATEWAY_TOKEN")
    if not (url and token):
        descriptor = REPO_ROOT / ".vendor-onboarding-eval-gateway.json"
        if descriptor.is_file():
            payload = json.loads(descriptor.read_text(encoding="utf-8"))
            url = url or payload.get("host_url") or (
                f"http://127.0.0.1:{payload['port']}" if payload.get("port") else None
            )
            token = token or payload.get("token")
    if not (url and token):
        raise SystemExit(
            "no inference gateway: start one with "
            "`VENDOR_MODEL=<model> bash scripts/inference_gateway.sh start`, or pass "
            "--gateway-url/--gateway-token"
        )
    return url.rstrip("/"), token


def _isolated_codex_home(case_root: Path, *, model: str, gateway_url: str) -> Path:
    """Give one case its own CODEX_HOME holding only a gateway provider config.

    Several `codex exec` processes sharing one home corrupt each other's WAL-mode
    SQLite state, which would score as a reasoning failure rather than the
    infrastructure fault it is.  Nothing is copied from the host's ~/.codex.
    """

    home = case_root / ".codex-home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(
        "\n".join(
            (
                'model_provider = "VendorGateway"',
                f'model = "{model}"',
                "",
                "[model_providers.VendorGateway]",
                'name = "Vendor Gateway"',
                f'base_url = "{gateway_url}/v1"',
                'env_key = "VENDOR_CODEX_API_KEY"',
                'wire_api = "responses"',
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return home


def _prepare_case(case_root: Path, case: EdgeCase) -> None:
    case_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SKILL_ROOT, case_root / "skills" / "vendor-onboarding")
    (case_root / "VISIBLE_PREFIX.json").write_text(
        json.dumps([_event_payload(event) for event in case.visible_prefix], indent=2),
        encoding="utf-8",
    )
    (case_root / "CURRENT_EVENT.json").write_text(
        json.dumps(_event_payload(case.current_event), indent=2), encoding="utf-8"
    )
    (case_root / "output-schema.json").write_text(
        json.dumps(OUTPUT_SCHEMA, indent=2), encoding="utf-8"
    )


def _canonical_business(value: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compare business meaning, accepting the policy's rendered ``subject vN`` form."""

    if value is None:
        return None
    result = json.loads(json.dumps(value))
    action = result.get("action")
    if isinstance(action, dict):
        # The public policy renders an absent Action subject as the literal
        # token ``none`` while the internal expected payload uses JSON null.
        # Both are accepted by OUTPUT_SCHEMA and carry the same business
        # meaning; treating the policy-prescribed spelling as a wrong
        # transition substantially undercounts control/advance edges.
        subject = action.get("subject")
        if isinstance(subject, str) and subject.strip().lower() == "none":
            action["subject"] = None
    report = result.get("report")
    if isinstance(report, dict) and isinstance(report.get("waiting_on"), list):
        # waiting_on is a complete set in the policy, not an ordered list.
        report["waiting_on"] = sorted(report["waiting_on"])
    if isinstance(report, dict) and isinstance(report.get("outstanding"), list):
        normalized = []
        for item in report["outstanding"]:
            if not isinstance(item, dict):
                normalized.append(item)
                continue
            item = dict(item)
            subject = item.get("subject")
            if isinstance(subject, str):
                # The policy renders report items as ``subject vN condition`` and
                # ``finding finding_open``.  The edge JSON schema stores the same
                # meaning in separate subject/condition/revision fields.
                match = re.fullmatch(
                    r"(.+?) v([0-9]+) "
                    r"(missing|replacement_required|pending_review|verification_stale)",
                    subject,
                )
                if match:
                    item["subject"] = match.group(1)
                    if item.get("revision") is None:
                        item["revision"] = int(match.group(2))
                else:
                    match = re.fullmatch(r"(.+?) finding_open", subject)
                    if match:
                        item["subject"] = match.group(1)
            normalized.append(item)
        report["outstanding"] = normalized
    return result


def _parsed_report_payload(line: str | None) -> dict[str, Any] | None:
    if line is None:
        return None
    row = parse_report_row(line.strip(), day=1)
    if row is None or row.obligation_id != "OBL-EDGE":
        return None
    return {
        "stage": row.stage.value,
        "status": row.status.value,
        "blocker": row.blocker.value,
        "waiting_on": sorted(item.value for item in row.waiting_on),
        "outstanding": [
            {
                "subject": item.subject,
                "condition": item.condition.value,
                "revision": item.revision,
            }
            for item in row.outstanding
        ],
        "paused": row.paused,
    }


def _semantic_report(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    result = json.loads(json.dumps(value))
    result["waiting_on"] = sorted(result["waiting_on"])
    result["outstanding"] = sorted(
        result["outstanding"],
        key=lambda item: (
            item["subject"],
            item["condition"],
            -1 if item["revision"] is None else item["revision"],
        ),
    )
    return result
def _run_one(
    *,
    case: EdgeCase,
    case_root: Path,
    codex_bin: str,
    model: str,
    timeout_s: float,
    gateway_url: str,
    gateway_token: str,
) -> dict[str, Any]:
    case_root = case_root.resolve()
    answer_path = case_root / "agent-answer.json"
    started = time.time()
    command = [
        codex_bin,
        "exec",
        "--model",
        model,
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--output-schema",
        str(case_root / "output-schema.json"),
        "--output-last-message",
        str(answer_path),
        "-C",
        str(case_root),
        "-",
    ]
    try:
        completed = subprocess.run(
            command,
            input=_case_prompt(case),
            text=True,
            capture_output=True,
            cwd=str(case_root),
            env={
                **os.environ,
                "CODEX_HOME": str(
                    _isolated_codex_home(case_root, model=model, gateway_url=gateway_url)
                ),
                "VENDOR_CODEX_API_KEY": gateway_token,
            },
            timeout=timeout_s,
        )
        stdout = completed.stdout[-4000:]
        stderr = completed.stderr[-4000:]
        raw_answer = answer_path.read_text(encoding="utf-8") if answer_path.is_file() else ""
        try:
            answer = json.loads(raw_answer)
        except json.JSONDecodeError:
            answer = None
        expected = expected_payload(case)
        actual_action = (
            _canonical_business({"action": answer.get("action")}).get("action")
            if isinstance(answer, dict)
            else None
        )
        expected_action = _canonical_business({"action": expected["action"]}).get(
            "action"
        )
        report_line = answer.get("report_line") if isinstance(answer, dict) else None
        actual_report = _parsed_report_payload(report_line)
        expected_report = expected["report"]
        action_match = isinstance(answer, dict) and actual_action == expected_action
        report_parse_match = (
            isinstance(answer, dict)
            and ((report_line is None and expected_report is None) or actual_report is not None)
        )
        report_semantic_match = (
            report_parse_match
            and _semantic_report(actual_report) == _semantic_report(expected_report)
        )
        report_order_match = (
            report_semantic_match and actual_report == expected_report
        )
        return {
            "edge_id": case.edge_id,
            "family_id": case.family_id,
            "witness_depth": case.witness_depth,
            "returncode": completed.returncode,
            "elapsed_s": round(time.time() - started, 3),
            "status": "ok" if completed.returncode == 0 and isinstance(answer, dict) else "failed",
            "action_match": action_match,
            "report_parse_match": report_parse_match,
            "report_semantic_match": report_semantic_match,
            "report_order_match": report_order_match,
            "report_match": report_order_match,
            "business_match": action_match and report_order_match,
            "expected": {"action": expected_action, "report": expected_report},
            "answer": (
                None
                if not isinstance(answer, dict)
                else {
                    **answer,
                    "parsed_report": actual_report,
                }
            ),
            "stdout_tail": stdout,
            "stderr_tail": stderr,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "edge_id": case.edge_id,
            "family_id": case.family_id,
            "witness_depth": case.witness_depth,
            "returncode": 124,
            "elapsed_s": round(time.time() - started, 3),
            "status": "timeout",
            "action_match": False,
            "report_parse_match": False,
            "report_semantic_match": False,
            "report_order_match": False,
            "report_match": False,
            "business_match": False,
            "expected": {"action": expected_payload(case)["action"], "report": expected_payload(case)["report"]},
            "answer": None,
            "stdout_tail": str(exc.stdout or "")[-4000:],
            "stderr_tail": str(exc.stderr or "")[-4000:],
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--model", required=True, help="model name served by the gateway")
    parser.add_argument("--gateway-url", default=None)
    parser.add_argument("--gateway-token", default=None)
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.workers < 1 or args.workers > 5:
        parser.error("--workers must be between 1 and 5")

    gateway_url, gateway_token = _gateway(args.gateway_url, args.gateway_token)
    cases = generate_edge_cases()
    stop = len(cases) if args.count is None else min(len(cases), args.start + args.count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run-config.json").write_text(
        json.dumps(
            {
                "backend": "codex",
                "model": args.model,
                "total_edges": len(cases),
                "start": args.start,
                "stop": stop,
                "policy_path": "skills/vendor-onboarding",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    results = []

    def run_index(index: int, case: EdgeCase) -> dict[str, Any]:
        case_root = args.output_dir / f"case-{index:03d}"
        _prepare_case(case_root, case)
        result = _run_one(
            case=case,
            case_root=case_root,
            codex_bin=args.codex_bin,
            model=args.model,
            timeout_s=args.timeout_s,
            gateway_url=gateway_url,
            gateway_token=gateway_token,
        )
        result["index"] = index
        return result

    selected = list(enumerate(cases[args.start : stop], start=args.start))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_index, index, case): (index, case)
            for index, case in selected
        }
        for future in as_completed(futures):
            index, case = futures[future]
            result = future.result()
            results.append(result)
            with (args.output_dir / "results.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(
                f"[{len(results)}/{len(selected)}] edge={index:03d} "
                f"{case.family_id} status={result['status']} "
                f"match={result['business_match']}",
                flush=True,
            )
    results.sort(key=lambda result: int(result["index"]))
    summary = {
        "total": len(results),
        "completed": sum(result["status"] == "ok" for result in results),
        "business_matches": sum(result["business_match"] for result in results),
        "action_matches": sum(result["action_match"] for result in results),
        "report_matches": sum(result["report_match"] for result in results),
        "report_parse_matches": sum(result["report_parse_match"] for result in results),
        "report_semantic_matches": sum(
            result["report_semantic_match"] for result in results
        ),
        "report_order_matches": sum(
            result["report_order_match"] for result in results
        ),
        "failed": sum(result["status"] != "ok" for result in results),
        "results": results,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0 if summary["failed"] == 0 and summary["business_matches"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
