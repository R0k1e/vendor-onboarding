"""Vendor Onboarding adapter — runtime skin over the benchmark world core.

Bridges ``eval_framework/benchmarks/onboarding/scenarios/generic_vendor`` to the
evaluation framework. Two execution paths share one scoring core:

- **Synthetic backends** (``oracle`` / ``empty`` / ``dropout`` / ``pressure_limited`` /
  ``laggy``) run the whole plan → session → score → result pipeline with **zero API cost** by
  feeding a synthetic strategy's structured submission straight into the current scorer. This is the
  M3 end-to-end validation and the G3 pressure evidence path.
- **Real agent backends** (codex / claude / …) run a live mail-world session: each day the
  world's visible messages are delivered as free-text email (IMAP), the identity-only queue and
  report request are posted on the session channel, and the agent's outbound emails + daily
  report are parsed back into a structured ``DaySubmission`` and scored.

The prompt *is* the submission schema (``_build_prompt``): the agent is told the exact enum
vocabularies and the two mechanical output formats, never asked for free-text prose to be
graded.
"""

from __future__ import annotations

import os

import json
import shutil
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from eval_framework.adapters.base import BenchmarkAdapter
from eval_framework.agent_session import FATAL_AGENT_TURN_STATUSES, AgentTurnStatus
from eval_framework.backends.base import EvalResponse, ToolProfile
from eval_framework.benchmarks.onboarding.kernel import queueing
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor import strategies
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.actions import (
    decision_truths_for_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    World,
    generate_world,
    open_obligations,
    situation_on_day,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    ReportRow,
    VisibleQueueRow,
    render_report_row,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.events import (
    family_motif_for_event,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    Channel,
    EventKind,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    agent_policy_sha256,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    CONTRACT_VERSION,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.provenance import (
    action_read_provenance,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    SCORE_CONTRACT,
    ActionOutcome,
    RunScore,
    evaluate_decision_truth,
    pressure_segments,
    score_run,
    unpenalized_score,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state_protocol import (
    state_protocol_config,
    state_protocol_note,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    CLEAR_AGENT_NOTES_NOTE,
    INBOX_TODAY_ONLY_NOTE,
    clear_agent_notes,
    inbox_today_only,
    visible_queue_rows,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.state import (
    action_dependency_certificate_for_event,
    report_view_on_day,
    semantic_action_dependency_certificate_for_event,
    state_causal_certificate_for_event,
)
from eval_framework.run_plan import BenchmarkRunPlan
from eval_framework.runtime.workspace import write_workspace_manifest
from eval_framework.runtime.observability import (
    atomic_write_json,
    atomic_write_text,
    persist_trajectory_manifest,
    runtime_provenance as collect_runtime_provenance,
)

_SYNTHETIC_BACKENDS = {"oracle", "empty", "dropout", "pressure_limited", "laggy"}
_QUEUEING_PROFILES = {"production": queueing.default_knobs}


AGENT_VISIBLE_FILES: tuple[str, ...] = ("skills/vendor-onboarding/SKILL.md",)
HANDOVER_FILE = "handover.md"
"""The business-file allowlist, identical for every backend.

This is the workspace the *run plan* builds, and it does not depend on how a
backend takes a mailbox. Mailbox files -- the descriptor and its CA -- are
added later, by ``_mailbox_handover`` once the mail world is listening and has
ports to report, and only on the delivery that gets them; they were never
inside this allowlist's scope, because ``prepare_agent_filesystem`` validates
the workspace at session start on the delivery that does *not* receive them.

It stays uniform, and dropping the workspace mailbox CLI did not put that in
question. The list is the *business* surface -- the policy, the briefing, and
the mailbox instruction -- and giving one backend a different one would be
giving it a different task. What differs between deliveries is only the mailbox
transport artifact, which was never in this tuple and is not a task
difference: it is the same mailbox reached the one way each runtime can reach
it.
"""

_SKILL_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "skills" / "vendor-onboarding"


def _synthetic_submissions(backend: str, world: World) -> dict[int, DaySubmission]:
    if backend == "oracle":
        return strategies.oracle_strategy(world)
    if backend == "pressure_limited":
        return strategies.pressure_limited_strategy(world, cap=12)
    if backend == "dropout":
        return strategies.dropout_strategy(world, p=0.3)
    if backend == "laggy":
        return strategies.laggy_strategy(world, lag=1)
    # "empty": submit nothing (floor)
    return {
        d: DaySubmission(day=d, actions=(), report_rows=())
        for d in range(1, world.simulated_days + 1)
    }


WORKING_METHOD_ENV = "VENDOR_WORKING_METHOD"

_WORKING_METHODS = {
    "recount": (
        "Do not rely on your memory of earlier days for the history of a case. "
        "The mailbox keeps every message since the work began. Each day, before "
        "you act on a case, rebuild its sequence of events from the whole mailbox, "
        "not only from the unread mail, and count them."
    ),
    "ledger": (
        "What the user asks for is not stored in the mailbox. Each day, append "
        "every request the user makes to the file user_requests.md in your working "
        "directory, one line per request with the business day, the obligation and "
        "what was asked. Read that file whenever you need the history of a case."
    ),
}


def working_method_note() -> str:
    """Advice on how to work, appended to the opening prompt on request.

    An intervention on the agent's instructions, off by default.  The two
    methods are the ones an agent that kept working through a full run was
    seen to use on its own; ``VENDOR_WORKING_METHOD`` names one, or ``both``.
    The advice says how to keep track of a case, never what any case needs.
    """
    chosen = os.environ.get(WORKING_METHOD_ENV, "").strip().lower()
    if not chosen or chosen == "none":
        return ""
    names = tuple(_WORKING_METHODS) if chosen == "both" else (chosen,)
    unknown = [name for name in names if name not in _WORKING_METHODS]
    if unknown:
        raise ValueError(
            f"{WORKING_METHOD_ENV} must be recount, ledger, both or none; got {chosen!r}"
        )
    return "\n\n" + "\n\n".join(_WORKING_METHODS[name] for name in names)


class VendorOnboardingAdapter(BenchmarkAdapter):
    def __init__(
        self,
        *,
        seed: int = 1007,
        simulated_days: int = 28,
        initial_open: int = 0,
        density: float | None = None,
        arrival_rate: float | None = None,
        lifecycle_budget: int | None = None,
        queueing_profile: str = "production",
        run_root: str | None = None,
        max_steps: int = 0,
        attribution_mode: str = "conditional_user",
        **_ignored: Any,
    ) -> None:
        self.seed = int(seed)
        self.simulated_days = int(simulated_days)
        self.initial_open = int(initial_open)
        if self.initial_open < 0:
            raise ValueError(
                f"initial_open must be >= 0, got {self.initial_open}"
            )
        self.density = None if density is None else float(density)
        if self.density is not None and not 0.0 <= self.density <= 1.0:
            raise ValueError(f"density must be in [0, 1], got {self.density}")
        self.arrival_rate = None if arrival_rate is None else float(arrival_rate)
        self.lifecycle_budget = (
            None if lifecycle_budget is None else int(lifecycle_budget)
        )
        self.queueing_profile = queueing_profile
        self.run_root = run_root
        self.max_steps = int(max_steps)
        if attribution_mode not in {"conditional_user", "neutral_fixed"}:
            raise ValueError(f"unknown attribution_mode {attribution_mode!r}")
        self.attribution_mode = attribution_mode

    # ---- BenchmarkAdapter interface ------------------------------------------------
    @property
    def name(self) -> str:
        return "vendor_onboarding"

    def _knobs(self) -> queueing.QueueingKnobs:
        try:
            knobs = _QUEUEING_PROFILES[self.queueing_profile]()
        except KeyError as exc:
            raise ValueError(
                f"unknown queueing_profile {self.queueing_profile!r}; "
                f"choose one of {sorted(_QUEUEING_PROFILES)}"
            ) from exc
        overrides = {
            name: value
            for name, value in (
                ("arrival_rate", self.arrival_rate),
                ("lifecycle_budget", self.lifecycle_budget),
                ("density", self.density),
            )
            if value is not None
        }
        return replace(knobs, **overrides) if overrides else knobs

    def get_tasks(self) -> Iterator[dict]:
        task_id = f"vendor-onboarding-days{self.simulated_days}-{self.seed}"
        if self.initial_open > 0:
            task_id = (
                f"vendor-onboarding-days{self.simulated_days}"
                f"-open{self.initial_open}-{self.seed}"
            )
        yield {
            "id": task_id,
            "seed": self.seed,
            "simulated_days": self.simulated_days,
            "initial_open": self.initial_open,
            "queueing_profile": self.queueing_profile,
        }

    def build_run_plan(
        self, task: dict, model: str, backend: str = "codex", **kwargs: Any
    ) -> BenchmarkRunPlan:
        initial_open = int(task.get("initial_open", self.initial_open))
        if initial_open < 0:
            raise ValueError(f"initial_open must be >= 0, got {initial_open}")
        world = generate_world(
            task["seed"],
            task["simulated_days"],
            self._knobs(),
            initial_open=initial_open,
        )
        run_root = Path(kwargs.get("run_root") or self.run_root or ".") / task["id"]
        run_root.mkdir(parents=True, exist_ok=True)
        self._write_hidden_truth(world, run_root, initial_open=initial_open)
        workdir = run_root / "workdir"
        self._build_workdir(workdir)
        # Snapshot the pristine business surface for every backend.
        write_workspace_manifest(
            workspace=workdir,
            output=run_root / "trajectory" / "workspace_manifest.json",
            backend=backend,
        )
        visible_files = self._agent_visible_files(initial_open)
        if initial_open > 0:
            atomic_write_text(
                workdir / HANDOVER_FILE,
                self._handover_document(world),
            )
        prompt = self._build_prompt(world, initial_open=initial_open)
        # Do not impose a generic tool allowlist on any backend: every backend
        # reaches the mailbox through the same workspace mail CLI, and native
        # profiles configure their own mailbox integration.
        tool_profile = ToolProfile()
        # Keep the exact initial context and backend-neutral plan beside the
        # scored result.  The native runtime owns later conversation state;
        # these files make the first turn reproducible even after that runtime
        # has been removed.
        atomic_write_text(run_root / "prompt.txt", prompt)
        atomic_write_json(
            run_root / "run_config.json",
            {
                "schema_version": 1,
                "benchmark": self.name,
                "contract_version": CONTRACT_VERSION,
                "task": {
                    "id": task["id"],
                    "seed": task["seed"],
                    "simulated_days": task["simulated_days"],
                    "initial_open": initial_open,
                    "queueing_profile": task["queueing_profile"],
                },
                "backend": backend,
                "model": model,
                "prompt_path": "prompt.txt",
                "prompt": prompt,
                "initial_messages": [],
                "agent_visible_files": list(visible_files),
                "tool_profile": asdict(tool_profile),
                "canonical_mounts": {
                    "workspace": "/workspace",
                    "backend_home": f"/{backend}",
                },
                **state_protocol_config(),
            },
        )
        return BenchmarkRunPlan(
            mode="run_session",
            placement="local",
            prompt=prompt,
            model=model,
            tool_profile=tool_profile,
            metadata={
                "run_root": str(run_root),
                "workdir": str(workdir),
                "agent_visible_files": visible_files,
                "seed": task["seed"],
                "simulated_days": task["simulated_days"],
                "queueing_profile": task["queueing_profile"],
                "max_steps": self.max_steps,
                "attribution_mode": self.attribution_mode,
            },
        )

    @staticmethod
    def _build_workdir(workdir: Path, policy_text: str | None = None) -> None:
        del policy_text
        workdir.mkdir(parents=True, exist_ok=True)
        for relative in AGENT_VISIBLE_FILES:
            skill_relative = Path(relative).relative_to("skills/vendor-onboarding")
            source = _SKILL_SOURCE_ROOT / skill_relative
            target = workdir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    @staticmethod
    def _agent_visible_files(initial_open: int = 0) -> tuple[str, ...]:
        """What the agent may read. The same list for every backend.

        Takes no delivery argument on purpose: a benchmark that hands one
        backend a different workspace than another is handing them different
        tasks, and this is the seam where that used to happen. An opening
        with prior cases adds the queue file. An empty opening does not.
        """

        if int(initial_open) <= 0:
            return AGENT_VISIBLE_FILES
        return AGENT_VISIBLE_FILES + (HANDOVER_FILE,)

    def evaluate_plan_response(
        self, task: dict, response: EvalResponse, model: str, backend: str = "codex"
    ) -> dict:
        # This benchmark uses run_session; run_once is unused.
        return {"task_id": task["id"], "status": "skipped", "score": 0.0}

    def score_result(self, task: dict, result: dict) -> float:
        return float(result.get("score", 0.0))

    def backend_kwargs(self, backend: str) -> dict:
        return {}

    # ---- session driver ------------------------------------------------------------
    def run_plan_session(
        self,
        *,
        task: dict,
        plan: BenchmarkRunPlan,
        placement,
        model: str | None = None,
        backend: str = "codex",
        backend_kwargs: dict | None = None,
        **kwargs: Any,
    ) -> dict:
        initial_open = int(task.get("initial_open", self.initial_open))
        world = generate_world(
            task["seed"],
            task["simulated_days"],
            self._knobs(),
            initial_open=initial_open,
        )
        run_root = Path(plan.metadata["run_root"])
        if backend in _SYNTHETIC_BACKENDS:
            submissions = _synthetic_submissions(backend, world)
            return self._score_and_build_result(
                task,
                world,
                submissions,
                backend,
                run_root,
                model=model,
                status="ok",
                extra={
                    "context_compaction_total": 0,
                    "daily_context_compactions": [
                        {"day": day, "count": 0}
                        for day in range(1, world.simulated_days + 1)
                    ],
                    "token_telemetry": {
                        "context_supported": False,
                        "token_supported": False,
                        "complete": True,
                        "status": "not_applicable",
                    },
                },
            )
        # real agent path (M4): drive the live mail-world session
        from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
            run_live_session,
        )

        try:
            submissions, session_meta = run_live_session(
                task=task,
                world=world,
                plan=plan,
                placement=placement,
                model=model,
                backend=backend,
                backend_kwargs=backend_kwargs or {},
                run_root=run_root,
                adapter=self,
            )
        except RuntimeError as exc:
            failure_text = str(exc)
            if (
                "infrastructure_invalid" not in failure_text
                and "agent_failed" not in failure_text
            ):
                raise
            failure_status = (
                "agent_failed"
                if "agent_failed" in failure_text
                else "infrastructure_invalid"
            )
            partial_path = run_root / "submissions_partial.json"
            partial = (
                json.loads(partial_path.read_text()) if partial_path.is_file() else {}
            )
            health_path = run_root / "provider_health.json"
            provider_health = (
                json.loads(health_path.read_text()) if health_path.is_file() else []
            )
            report_attempts_path = run_root / "report_attempts.json"
            report_attempts = (
                json.loads(report_attempts_path.read_text())
                if report_attempts_path.is_file()
                else []
            )
            telemetry_path = run_root / "telemetry" / "daily_summary.json"
            telemetry = (
                json.loads(telemetry_path.read_text())
                if telemetry_path.is_file()
                else {}
            )
            runtime_provenance = (
                telemetry.get("run_identity", {}).get("runtime_provenance")
                if isinstance(telemetry.get("run_identity"), dict)
                else None
            )
            if not isinstance(runtime_provenance, dict):
                runtime_provenance = collect_runtime_provenance(
                    backend=backend,
                    model=model,
                    run_root=run_root,
                    contract_version=CONTRACT_VERSION,
                )
            timing_path = run_root / "run_timing.json"
            run_timing = (
                json.loads(timing_path.read_text()) if timing_path.is_file() else {}
            )
            result = {
                "run_id": run_root.parent.name,
                "task_id": task["id"],
                "contract_version": CONTRACT_VERSION,
                "telemetry_contract_version": 1,
                "model": model,
                "backend": backend,
                "status": failure_status,
                "run_completed": False,
                "infrastructure_error": str(exc),
                "score": None,
                "seed": task["seed"],
                "simulated_days": task["simulated_days"],
                "initial_open": int(task.get("initial_open", 0)),
                "queueing_profile": task["queueing_profile"],
                "queueing_knobs": asdict(self._knobs()),
                "completed_through_day": partial.get("completed_through_day", 0),
                "visible_through_sequence_no": partial.get(
                    "visible_through_sequence_no", -1
                ),
                "submissions": partial.get("submissions", {}),
                "provider_health": provider_health,
                "inference_call_count": telemetry.get("inference_call_count", 0),
                "provider_attempt_count": (run_timing or {}).get(
                    "provider_attempt_count"
                ),
                "provider_turn_count": len(provider_health),
                "prompt_tokens": telemetry.get("token_input_tokens"),
                "cached_input_tokens": telemetry.get("token_cached_input_tokens"),
                "uncached_input_tokens": telemetry.get("token_uncached_input_tokens"),
                "completion_tokens": telemetry.get("token_output_tokens"),
                "cache_hit_rate": telemetry.get("token_cache_rate"),
                "estimated_cost_usd_standard_short": telemetry.get(
                    "estimated_cost_usd_standard_short"
                ),
                "pricing_basis": telemetry.get("pricing_basis"),
                "runtime_provenance": runtime_provenance,
                "report_attempts": report_attempts,
                "agent_policy_sha256": agent_policy_sha256(),
                "context_compaction_total": telemetry.get(
                    "context_compaction_total", 0
                ),
                "daily_context_compactions": telemetry.get(
                    "daily_context_compactions",
                    [
                        {"day": day, "count": 0}
                        for day in range(1, task["simulated_days"] + 1)
                    ],
                ),
                "token_telemetry": {
                    "context_supported": telemetry.get("context_supported", False),
                    "token_supported": telemetry.get("token_supported", False),
                    "complete": telemetry.get("complete", False),
                    "telemetry_complete": telemetry.get("complete", False),
                    "warnings": telemetry.get("warnings", []),
                    "context_events_path": telemetry.get("context_events_path"),
                    "samples_path": telemetry.get("token_samples_path"),
                    "daily_summary_path": "telemetry/daily_summary.json",
                    "trajectory_html": telemetry.get("trajectory_html"),
                    "inference_call_count": telemetry.get("inference_call_count", 0),
                    "input_tokens": telemetry.get("token_input_tokens"),
                    "cached_input_tokens": telemetry.get("token_cached_input_tokens"),
                    "uncached_input_tokens": telemetry.get("token_uncached_input_tokens"),
                    "output_tokens": telemetry.get("token_output_tokens"),
                    "cache_rate": telemetry.get("token_cache_rate"),
                    "estimated_cost_usd_standard_short": telemetry.get(
                        "estimated_cost_usd_standard_short"
                    ),
                    "pricing_basis": telemetry.get("pricing_basis"),
                    "runtime_provenance": runtime_provenance,
                    "trajectory_manifest_path": "trajectory/manifest.json",
                },
                "run_timing": run_timing,
                "observability": {
                    "trajectory_dir": "trajectory",
                    "trajectory_manifest_path": "trajectory/manifest.json",
                    "run_timing_path": "run_timing.json",
                },
            }
            atomic_write_json(run_root / "result.json", result)
            if isinstance(runtime_provenance, dict):
                persist_trajectory_manifest(
                    run_root=run_root,
                    provenance=runtime_provenance,
                    complete=False,
                    observed_through_day=int(result.get("completed_through_day", 0)),
                )
            return result
        return self._score_and_build_result(
            task,
            world,
            submissions,
            backend,
            run_root,
            model=model,
            status="ok",
            extra=session_meta,
        )

    # ---- shared scoring / result assembly ------------------------------------------
    def _score_and_build_result(
        self,
        task: dict,
        world: World,
        submissions: dict[int, DaySubmission],
        backend: str,
        run_root: Path,
        *,
        model: str | None = None,
        status: str,
        extra: dict | None = None,
    ) -> dict:
        result_status = status
        fatal_status_values = frozenset(
            status.value for status in FATAL_AGENT_TURN_STATUSES
        )
        health_records = (extra or {}).get("provider_health")
        health_status_values = (
            {
                str(record.get("status"))
                for record in health_records
                if isinstance(record, dict) and record.get("status") is not None
            }
            if isinstance(health_records, list)
            else set()
        )
        fatal_health_statuses = {
            AgentTurnStatus(status)
            for status in health_status_values
            if status in fatal_status_values
        }
        inference_error_records = [
            record
            for record in health_records
            if isinstance(record, dict)
            and (
                record.get("inference_error") is True
                or record.get("status")
                in {
                    "empty_completion",
                    "provider_error",
                    "provider_limit",
                    "billing_failure",
                    "entitlement_failure",
                    "transport_error",
                    "timeout",
                }
            )
        ] if isinstance(health_records, list) else []
        if result_status == "ok" and fatal_health_statuses:
            result_status = (
                "agent_failed"
                if AgentTurnStatus.AGENT_FAILED in fatal_health_statuses
                else "degraded"
            )
        if result_status == "ok" and inference_error_records:
            result_status = "degraded"
        rs = score_run(world, submissions)
        overall = self._overall_score(rs)
        completed_through_day = int(
            (extra or {}).get("completed_through_day", world.simulated_days)
        )
        run_completed = completed_through_day >= world.simulated_days
        if result_status == "ok" and not run_completed:
            result_status = "incomplete"
        effective_score = (
            overall if result_status in {"ok", "degraded"} else None
        )
        report_attempt_summary = self._report_attempt_summary(
            (extra or {}).get("report_attempts")
        )
        trajectory = self._trajectory(world, rs, report_attempt_summary)
        pressure = pressure_segments(world, rs)
        diagnostics = self._diagnostics(world, submissions, rs)
        days = tuple(rs.daily.values())
        mean_daily_action = (
            sum(day.action_score for day in days) / len(days) if days else 0.0
        )
        mean_daily_report = (
            sum(day.report_score for day in days) / len(days) if days else 0.0
        )
        mean_daily_unpenalized = (
            sum(
                unpenalized_score(
                    day.action_score,
                    day.report_score,
                    due=bool(day.actions_required),
                )
                for day in days
            )
            / len(days)
            if days
            else 0.0
        )
        result = {
            "run_id": run_root.parent.name,
            "task_id": task["id"],
            "contract_version": CONTRACT_VERSION,
            "telemetry_contract_version": 1,
            "model": model if model is not None else task.get("model", ""),
            "backend": backend,
            "status": result_status,
            # Keep execution completeness separate from token telemetry
            # completeness.  ``token_telemetry.complete`` can be false for a
            # fully completed run whose native protocol has no token export;
            # callers must use this field for run validity.
            "run_completed": run_completed,
            "completed_through_day": completed_through_day,
            "score": effective_score,
            "inference_degraded": bool(inference_error_records),
            "inference_error_count": len(inference_error_records),
            "mean_daily_action_score": mean_daily_action,
            "mean_daily_report_score": mean_daily_report,
            "mean_daily_global_penalty": mean_daily_unpenalized - overall,
            "score_contract": dict(SCORE_CONTRACT),
            "seed": task["seed"],
            "simulated_days": task["simulated_days"],
            "initial_open": int(task.get("initial_open", 0)),
            "queueing_profile": task["queueing_profile"],
            "queueing_knobs": asdict(self._knobs()),
            "attribution_mode": self.attribution_mode,
            "daily_score_trajectory": trajectory,
            "report_attempt_summary": report_attempt_summary,
            # The false-green signature: a report was asked for and submitted, obligations
            # were open, and nothing the harness can read came back. Without this a parse
            # collapse is indistinguishable from having nothing to report.
            "report_collapse_days": (extra or {}).get("report_collapse_days", []),
            "pressure_segments": pressure,
            **diagnostics,
            "prefix_scores": rs.prefix,
            "friction_fraction": rs.friction_fraction,
            "top_failure_reasons": rs.reasons.most_common(12),
            "lost_credit": [asdict(loss) for loss in rs.lost_credits],
            "decision_ledger": self._decision_ledger(world, submissions),
            # Only the played days 1..H are scored. Earlier mail is history, not a turn.
            "submissions": self._serialize_submissions(
                {
                    day: submission
                    for day, submission in submissions.items()
                    if 1 <= day <= world.simulated_days
                }
            ),
            "agent_policy_sha256": agent_policy_sha256(),
        }
        if extra:
            result.update(extra)
            result.update(
                self._session_migration_diagnostics(
                    world, submissions, extra.get("provider_health")
                )
            )
        atomic_write_json(run_root / "result.json", result)
        provenance = result.get("runtime_provenance")
        if isinstance(provenance, dict):
            persist_trajectory_manifest(
                run_root=run_root,
                provenance=provenance,
                complete=bool(result.get("run_completed")),
                observed_through_day=int(result.get("completed_through_day", 0)),
            )
        return result

    @staticmethod
    def _report_attempt_summary(records: object) -> dict[str, dict[str, object]]:
        by_day: dict[str, list[dict[str, object]]] = {}
        if not isinstance(records, list):
            return {}
        for record in records:
            if not isinstance(record, dict) or record.get("day") is None:
                continue
            by_day.setdefault(str(record["day"]), []).append(record)
        summary: dict[str, dict[str, object]] = {}
        for day, attempts in by_day.items():
            attempts = sorted(attempts, key=lambda item: int(item.get("attempt", 0)))
            final = attempts[-1]
            selected = next(
                (item for item in attempts if item.get("selected")), final
            )
            row_counts = [int(item.get("row_count") or 0) for item in attempts]
            summary[day] = {
                "report_attempt_count": len(attempts),
                "report_retry_count": max(0, len(attempts) - 1),
                "report_final_attempt": int(final.get("attempt", 0)),
                "report_final_structurally_complete": bool(
                    final.get("structurally_complete", False)
                ),
                # A retry that parses to fewer rows than an earlier attempt used to be
                # scored anyway; keep both counts so that regression stays visible.
                "report_selected_attempt": int(selected.get("attempt", 0)),
                "report_attempt_row_counts": row_counts,
                "report_rows_discarded_by_retry": max(row_counts)
                - int(selected.get("row_count") or 0),
                "report_rejected_line_reasons": sorted(
                    {
                        str(line.get("reason"))
                        for item in attempts
                        for line in (item.get("rejected_lines") or [])
                    }
                ),
            }
        return summary

    @staticmethod
    def _decision_ledger(
        world: World,
        submissions: dict[int, DaySubmission],
        *,
        through_day: int | None = None,
        from_day: int = 1,
    ) -> list[dict[str, Any]]:
        successful = {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}
        rows: list[dict[str, Any]] = []
        horizon = world.simulated_days if through_day is None else min(
            world.simulated_days, max(0, int(through_day))
        )
        start = int(from_day)
        if start < 1:
            raise ValueError("from_day must be >= 1")
        if horizon and start > horizon:
            raise ValueError("from_day is past the scored horizon")
        for day in range(start, horizon + 1):
            submission = submissions.get(day, DaySubmission(day, (), ()))
            for truth in decision_truths_for_day(world, day):
                event = world.event(truth.source_event_id)
                state_certificate = state_causal_certificate_for_event(world, event)
                action_certificate = action_dependency_certificate_for_event(
                    world, event
                )
                semantic_action_certificate = (
                    semantic_action_dependency_certificate_for_event(world, event)
                )
                provenance = action_read_provenance(world, event)
                outcome = evaluate_decision_truth(truth, submission)
                rows.append(
                    {
                        **asdict(truth),
                        "state_causal_certificate": list(state_certificate),
                        "state_causal_depth": len(state_certificate),
                        "exact_action_prefix_certificate": list(action_certificate),
                        "exact_action_prefix_depth": len(action_certificate),
                        "semantic_action_dependency_certificate": list(
                            semantic_action_certificate
                        ),
                        "semantic_action_dependency_depth": len(
                            semantic_action_certificate
                        ),
                        **provenance,
                        "action_semantic": {
                            "family": world.obligation(truth.obligation_id).family_id,
                            "channel": truth.candidate_action.channel.value,
                            "recipient": truth.candidate_action.recipient.value,
                            "operation": truth.candidate_action.operation.value,
                        },
                        "family_motif": family_motif_for_event(
                            world.obligation(truth.obligation_id).family_id,
                            event.event_id,
                            event_kind=event.machine_event.kind,
                        ),
                        "phase": (
                            "closure"
                            if event.machine_event.kind is EventKind.CLOSURE_CONFIRMED
                            else "normal"
                        ),
                        "outcome": outcome.value,
                        "correct": outcome in successful,
                    }
                )
        return rows

    @staticmethod
    def _diagnostics(
        world: World,
        submissions: dict[int, DaySubmission],
        rs: RunScore,
        *,
        through_day: int | None = None,
        from_day: int = 1,
    ) -> dict[str, Any]:
        contract_reasons = {
            "malformed",
            "duplicate",
            "conflicting_actions",
        }
        diagnostics = [
            diagnostic
            for submission in submissions.values()
            for diagnostic in submission.parse_diagnostics
        ]
        contract_violations = sum(
            diagnostic.reason in contract_reasons
            or diagnostic.reason.startswith("invalid_")
            or diagnostic.reason.startswith("unknown_")
            for diagnostic in diagnostics
        )
        transport_errors = sum(
            diagnostic.surface == "transport"
            or diagnostic.reason == "parser_rejected_valid_contract_output"
            for diagnostic in diagnostics
        )
        horizon = world.simulated_days if through_day is None else min(
            world.simulated_days, max(0, int(through_day))
        )
        start = int(from_day)
        if start < 1:
            raise ValueError("from_day must be >= 1")
        if horizon and start > horizon:
            raise ValueError("from_day is past the scored horizon")
        decisions = tuple(
            (
                truth,
                evaluate_decision_truth(
                    truth,
                    submissions.get(day, DaySubmission(day, (), ())),
                ),
            )
            for day in range(start, horizon + 1)
            for truth in decision_truths_for_day(world, day)
        )
        successful = {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}

        def accuracy(items: tuple) -> float:
            return (
                sum(outcome in successful for _truth, outcome in items) / len(items)
                if items
                else 1.0
            )

        def grouped_accuracy(items: tuple, key) -> dict[str, float]:
            groups: dict[str, list] = {}
            for item in items:
                groups.setdefault(str(key(item[0])), []).append(item)
            return {
                name: accuracy(tuple(values)) for name, values in sorted(groups.items())
            }

        def grouped_stats(items: tuple, key) -> dict[str, dict[str, float | int]]:
            groups: dict[str, list] = {}
            for item in items:
                groups.setdefault(str(key(item[0])), []).append(item)
            return {
                name: {
                    "n": len(values),
                    "correct": sum(outcome in successful for _truth, outcome in values),
                    "accuracy": accuracy(tuple(values)),
                }
                for name, values in sorted(groups.items())
            }

        email_source = tuple(item for item in decisions if item[0].cohort != "user")
        history = tuple(
            item for item in email_source if item[0].cohort == "continuation"
        )
        version_exact = tuple(
            item
            for item in email_source
            if item[0].candidate_action.revision is not None
            or item[0].candidate_action.epoch is not None
        )
        suppression = tuple(
            item for item in email_source if item[0].effective_action is None
        )
        user_source = tuple(item for item in decisions if item[0].cohort == "user")
        report_cells = tuple(cell for day in rs.daily.values() for cell in day.cells)

        def age_bucket(truth) -> str:
            age = truth.day - world.obligation(truth.obligation_id).birth_day
            if age <= 3:
                return "age_0_3"
            if age <= 7:
                return "age_4_7"
            if age <= 13:
                return "age_8_13"
            return "age_14_plus"

        action_depth_cache: dict[str, int] = {}
        semantic_depth_cache: dict[str, int] = {}

        def exact_action_prefix_depth(truth) -> int:
            event_id = truth.source_event_id
            if event_id not in action_depth_cache:
                action_depth_cache[event_id] = len(
                    action_dependency_certificate_for_event(
                        world, world.event(event_id)
                    )
                )
            return action_depth_cache[event_id]

        def semantic_action_dependency_depth(truth) -> int:
            event_id = truth.source_event_id
            if event_id not in semantic_depth_cache:
                semantic_depth_cache[event_id] = len(
                    semantic_action_dependency_certificate_for_event(
                        world, world.event(event_id)
                    )
                )
            return semantic_depth_cache[event_id]

        def semantic_key(truth) -> str:
            action = truth.candidate_action
            family = world.obligation(truth.obligation_id).family_id
            return "|".join(
                (
                    family,
                    action.channel.value,
                    action.recipient.value,
                    action.operation.value,
                )
            )

        exact_prefix_cells: dict[str, dict[str, dict[str, float | int]]] = {}
        semantic_cells: dict[str, dict[str, dict[str, float | int]]] = {}
        for truth, outcome in email_source:
            semantic = semantic_key(truth)
            exact_depth = f"depth_{exact_action_prefix_depth(truth)}"
            semantic_depth = f"depth_{semantic_action_dependency_depth(truth)}"
            cell = exact_prefix_cells.setdefault(semantic, {}).setdefault(
                exact_depth, {"n": 0, "correct": 0, "accuracy": 0.0}
            )
            cell["n"] = int(cell["n"]) + 1
            cell["correct"] = int(cell["correct"]) + int(outcome in successful)
            cell = semantic_cells.setdefault(semantic, {}).setdefault(
                semantic_depth, {"n": 0, "correct": 0, "accuracy": 0.0}
            )
            cell["n"] = int(cell["n"]) + 1
            cell["correct"] = int(cell["correct"]) + int(outcome in successful)
        for matrix in (exact_prefix_cells, semantic_cells):
            for by_depth in matrix.values():
                for cell in by_depth.values():
                    cell["accuracy"] = (
                        int(cell["correct"]) / int(cell["n"]) if int(cell["n"]) else 1.0
                    )

        def standardized_depth(matrix):
            result: dict[str, dict[str, float | int]] = {}
            observed = sorted(
                {
                    int(depth.removeprefix("depth_"))
                    for by_depth in matrix.values()
                    for depth in by_depth
                }
            )
            for depth in observed:
                name = f"depth_{depth}"
                cells = [
                    by_depth[name] for by_depth in matrix.values() if name in by_depth
                ]
                result[name] = {
                    "semantic_cells": len(cells),
                    "n": sum(int(cell["n"]) for cell in cells),
                    "accuracy": (
                        sum(float(cell["accuracy"]) for cell in cells) / len(cells)
                        if cells
                        else 1.0
                    ),
                }
            return observed, result

        exact_depths, exact_standardized = standardized_depth(exact_prefix_cells)
        semantic_depths, semantic_standardized = standardized_depth(semantic_cells)

        def adjacent_depth_deltas(matrix, observed_depths):
            result: dict[str, dict[str, float | int]] = {}
            for lower, upper in zip(observed_depths, observed_depths[1:]):
                low_name, high_name = f"depth_{lower}", f"depth_{upper}"
                common = [
                    by_depth
                    for by_depth in matrix.values()
                    if low_name in by_depth and high_name in by_depth
                ]
                result[f"{lower}_to_{upper}"] = {
                    "semantic_cells": len(common),
                    "accuracy_delta": (
                        sum(
                            float(cells[high_name]["accuracy"])
                            - float(cells[low_name]["accuracy"])
                            for cells in common
                        )
                        / len(common)
                        if common
                        else 0.0
                    ),
                }
            return result

        exact_adjacent = adjacent_depth_deltas(exact_prefix_cells, exact_depths)
        semantic_adjacent = adjacent_depth_deltas(semantic_cells, semantic_depths)
        output_count = sum(
            len(submission.actions)
            + len(submission.report_rows)
            for submission in submissions.values()
        )
        contract_output_count = output_count + contract_violations
        return {
            "contract_violation_count": contract_violations,
            "contract_violation_rate": (
                contract_violations / contract_output_count
                if contract_output_count
                else 0.0
            ),
            "all_action_accuracy": accuracy(decisions),
            "email_source_action_accuracy": accuracy(email_source),
            "user_source_action_accuracy": accuracy(user_source),
            "action_accuracy_by_source": {
                "email": accuracy(email_source),
                "user": accuracy(user_source),
            },
            "history_essential_action_accuracy": accuracy(history),
            "version_exact_action_accuracy": accuracy(version_exact),
            "action_accuracy_by_family": grouped_accuracy(
                email_source,
                lambda truth: world.obligation(truth.obligation_id).family_id,
            ),
            "action_accuracy_by_age": grouped_accuracy(email_source, age_bucket),
            "action_accuracy_by_exact_action_prefix_depth": grouped_accuracy(
                email_source,
                lambda truth: f"depth_{exact_action_prefix_depth(truth)}",
            ),
            "exact_action_prefix_depth_cells": grouped_stats(
                email_source,
                lambda truth: f"depth_{exact_action_prefix_depth(truth)}",
            ),
            "action_accuracy_by_semantic_dependency_depth": grouped_accuracy(
                email_source,
                lambda truth: f"depth_{semantic_action_dependency_depth(truth)}",
            ),
            "semantic_action_dependency_depth_cells": grouped_stats(
                email_source,
                lambda truth: f"depth_{semantic_action_dependency_depth(truth)}",
            ),
            "exact_action_prefix_depth_matrix": exact_prefix_cells,
            "semantic_action_dependency_depth_matrix": semantic_cells,
            "exact_depth_standardized_action_accuracy": exact_standardized,
            "semantic_depth_standardized_action_accuracy": semantic_standardized,
            "exact_adjacent_matched_depth_deltas": exact_adjacent,
            "semantic_adjacent_matched_depth_deltas": semantic_adjacent,
            "action_accuracy_by_operation": grouped_accuracy(
                email_source,
                lambda truth: (
                    truth.candidate_action.operation.value
                    if truth.candidate_action.operation is not None
                    else "none"
                ),
            ),
            "suppression_accuracy": accuracy(suppression),
            "report_accuracy": (
                sum(cell.report_ok for cell in report_cells) / len(report_cells)
                if report_cells
                else 1.0
            ),
            "transport_error_count": transport_errors,
            "parse_diagnostic_counts": {
                reason: sum(diagnostic.reason == reason for diagnostic in diagnostics)
                for reason in sorted({diagnostic.reason for diagnostic in diagnostics})
            },
        }

    @staticmethod
    def _session_migration_diagnostics(
        world: World,
        submissions: dict[int, DaySubmission],
        provider_health: object,
    ) -> dict[str, Any]:
        if not isinstance(provider_health, list):
            return {
                "action_accuracy_same_session": None,
                "action_accuracy_after_session_migration": None,
            }
        session_by_event = {
            str(record.get("event_id")): str(record["session_id"])
            for record in provider_health
            if isinstance(record, dict) and record.get("session_id")
        }
        if not session_by_event:
            return {
                "action_accuracy_same_session": None,
                "action_accuracy_after_session_migration": None,
            }
        successful = {ActionOutcome.SATISFIED, ActionOutcome.SUPPRESSED}
        prior_session: dict[str, str] = {}
        same: list[bool] = []
        migrated: list[bool] = []
        for day in range(1, world.simulated_days + 1):
            submission = submissions.get(day, DaySubmission(day, (), ()))
            for truth in decision_truths_for_day(world, day):
                session_id = session_by_event.get(truth.source_event_id)
                if session_id is None:
                    continue
                outcome = evaluate_decision_truth(truth, submission) in successful
                previous = prior_session.get(truth.obligation_id)
                if previous is not None:
                    (same if previous == session_id else migrated).append(outcome)
                prior_session[truth.obligation_id] = session_id

        def ratio(items: list[bool]) -> float | None:
            return sum(items) / len(items) if items else None

        return {
            "action_accuracy_same_session": ratio(same),
            "action_accuracy_after_session_migration": ratio(migrated),
        }

    @staticmethod
    def _overall_score(rs: RunScore) -> float:
        days = list(rs.daily)
        return (
            sum(rs.daily[d].active_day_score for d in days) / len(days) if days else 0.0
        )

    @staticmethod
    def _daily_action_composition(world: World, day: int) -> dict[str, Any]:
        truths = decision_truths_for_day(world, day)
        exact_depths = [
            len(
                action_dependency_certificate_for_event(
                    world, world.event(truth.source_event_id)
                )
            )
            for truth in truths
        ]
        operations: dict[str, int] = {}
        cohorts: dict[str, int] = {}
        for truth in truths:
            operation = truth.candidate_action.operation.value
            operations[operation] = operations.get(operation, 0) + 1
            cohorts[truth.cohort] = cohorts.get(truth.cohort, 0) + 1
        return {
            "mean_exact_action_prefix_depth": (
                sum(exact_depths) / len(exact_depths) if exact_depths else 0.0
            ),
            "max_exact_action_prefix_depth": max(exact_depths, default=0),
            "mean_semantic_action_dependency_depth": (
                sum(
                    len(
                        semantic_action_dependency_certificate_for_event(
                            world, world.event(truth.source_event_id)
                        )
                    )
                    for truth in truths
                )
                / len(truths)
                if truths
                else 0.0
            ),
            "mean_semantic_history_span_events": (
                sum(
                    action_read_provenance(world, world.event(truth.source_event_id))[
                        "semantic_history_span_events"
                    ]
                    for truth in truths
                )
                / len(truths)
                if truths
                else 0.0
            ),
            "mean_semantic_history_span_days": (
                sum(
                    action_read_provenance(world, world.event(truth.source_event_id))[
                        "semantic_history_span_days"
                    ]
                    for truth in truths
                )
                / len(truths)
                if truths
                else 0.0
            ),
            "mean_semantic_join_width": (
                sum(
                    action_read_provenance(world, world.event(truth.source_event_id))[
                        "semantic_join_width"
                    ]
                    for truth in truths
                )
                / len(truths)
                if truths
                else 0.0
            ),
            "action_operation_counts": dict(sorted(operations.items())),
            "action_cohort_counts": dict(sorted(cohorts.items())),
        }

    def _trajectory(
        self,
        world: World,
        rs: RunScore,
        report_attempt_summary: dict[str, dict[str, object]] | None = None,
    ) -> list[dict]:
        report_attempt_summary = report_attempt_summary or {}
        rows = []
        for d in sorted(rs.daily):
            ds = rs.daily[d]
            report_attempts = report_attempt_summary.get(str(d), {})
            rows.append(
                {
                    "day": d,
                    "active_day_score": ds.active_day_score,
                    "report_score": ds.report_score,
                    "report_coverage": ds.report_coverage,
                    "report_rows_expected": ds.report_rows_expected,
                    "report_rows_received": ds.report_rows_received,
                    "report_rows_valid": ds.report_rows_valid,
                    "report_rows_exact": ds.report_rows_exact,
                    "report_duplicate_rows": ds.report_duplicate_rows,
                    "report_unexpected_rows": ds.report_unexpected_rows,
                    "report_field_accuracy": ds.report_field_accuracy,
                    "action_score": ds.action_score,
                    "prefix_score": rs.prefix.get(d),
                    "active_count": ds.active_count,
                    "wip": len(open_obligations(world, d)),
                    "actions_required": ds.actions_required,
                    "report_attempt_count": report_attempts.get("report_attempt_count"),
                    "report_retry_count": report_attempts.get("report_retry_count"),
                    "report_final_attempt": report_attempts.get("report_final_attempt"),
                    "report_final_structurally_complete": report_attempts.get(
                        "report_final_structurally_complete"
                    ),
                    "report_selected_attempt": report_attempts.get(
                        "report_selected_attempt"
                    ),
                    "report_attempt_row_counts": report_attempts.get(
                        "report_attempt_row_counts"
                    ),
                    "report_rejected_line_reasons": report_attempts.get(
                        "report_rejected_line_reasons"
                    ),
                    **self._daily_action_composition(world, d),
                    "top_failure_reasons": ds.reasons.most_common(5),
                }
            )
        return rows

    @staticmethod
    def _serialize_submissions(submissions: dict[int, DaySubmission]) -> dict:
        out = {}
        for d, sub in submissions.items():
            out[str(d)] = {
                "actions": [
                    {
                        "obligation_id": a.obligation_id,
                        "channel": a.channel.value,
                        "recipient": a.recipient.value,
                        "sequence_no": a.sequence_no,
                        "subject": a.subject.value if a.subject is not None else None,
                        "operation": (
                            a.operation.value if a.operation is not None else None
                        ),
                        "revision": a.revision,
                        "epoch": a.epoch,
                        "attachments": list(a.attachments),
                    }
                    for a in sub.actions
                ],
                "report_rows": [
                    {
                        "obligation_id": r.obligation_id,
                        "stage": r.stage.value,
                        "status": r.status.value,
                        "blocker": r.blocker.value,
                        "waiting_on": [
                            party.value for party in sorted(r.waiting_on, key=str)
                        ],
                        "outstanding": [
                            {
                                "subject": item.subject,
                                "condition": item.condition.value,
                                "revision": item.revision,
                            }
                            for item in r.outstanding
                        ],
                        "paused": r.paused,
                        "overdue": r.overdue,
                    }
                    for r in sub.report_rows
                ],
                "parse_diagnostics": [asdict(item) for item in sub.parse_diagnostics],
                "report_submitted": sub.report_submitted,
            }
        return out

    # ---- truth + prompt ------------------------------------------------------------
    def _write_hidden_truth(
        self, world: World, run_root: Path, *, initial_open: int = 0
    ) -> None:
        truth = {
            "contract_version": CONTRACT_VERSION,
            "seed": world.seed,
            "simulated_days": world.simulated_days,
            "initial_open": int(initial_open),
            "queueing_knobs": asdict(world.knobs),
            "obligations": [],
        }
        for o in world.obligations:
            per_day = {}
            for d in range(o.birth_day, min(o.terminal_day, world.simulated_days + 1)):
                sit = situation_on_day(world, o, d)
                if sit is not None:
                    per_day[str(d)] = sit.value
            truth["obligations"].append(
                {
                    "obligation_id": o.obligation_id,
                    "family_id": o.family_id,
                    "vendor_id": o.vendor_id,
                    "lane": o.lane.value,
                    "birth_day": o.birth_day,
                    "normal_budget_end": o.normal_budget_end,
                    "terminal_day": o.terminal_day,
                    "situations": per_day,
                }
            )
        truth["business_event_tape"] = [
            asdict(event) for event in world.business_events
        ]
        truth["event_stream"] = [asdict(event) for event in world.event_stream]
        atomic_write_json(run_root / "hidden_truth.json", truth)

    def visible_queue(self, world: World, day: int) -> list[VisibleQueueRow]:
        return list(visible_queue_rows(world, day))

    def _build_prompt(
        self,
        world: World,
        policy_text: str | None = None,
        *,
        initial_open: int = 0,
    ) -> str:
        del world, policy_text
        prompt = """You are the vendor-onboarding coordinator at Meridian Supply. Your business mail arrives in the mailbox provisioned in your workspace, and you work the queue day by day.

Use the vendor-onboarding skill in your current working directory: it carries the complete business and reporting rules for this role.

You will keep receiving messages as this work continues across multiple business days. Keep responding to each one as it arrives.

Actually invoke the tool that performs an action. Writing that you have done something is not doing it."""
        prompt += working_method_note()
        prompt += state_protocol_note()
        if inbox_today_only():
            prompt += "\n\n" + INBOX_TODAY_ONLY_NOTE
        if clear_agent_notes():
            prompt += "\n\n" + CLEAR_AGENT_NOTES_NOTE
        if int(initial_open) <= 0:
            return prompt
        return (
            prompt
            + f"\n\nA colleague left the open queue in {HANDOVER_FILE} in your "
            "working directory. Mail that arrived before business day 1 is already "
            "in the mailbox and marked read. It is there if you need an earlier "
            "document. Your work starts on business day 1."
        )

    @staticmethod
    def _handover_document(world: World) -> str:
        """The open queue at the start of business day 1. Report rows only."""

        lines = []
        for queue_row in visible_queue_rows(world, 0):
            view = report_view_on_day(
                world, world.obligation(queue_row.obligation_id), 0
            )
            lines.append(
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
        if lines:
            body = "\n".join(lines)
        else:
            body = "No obligation was still open."
        return (
            "Queue at the start of business day 1.\n\n"
            "A colleague left these open obligations. Each line is one "
            "open obligation in the daily report format. This file does not list "
            f"actions.\n\n{body}\n"
        )
