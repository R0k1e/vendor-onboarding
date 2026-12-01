"""Vendor Onboarding evaluation runner.

Drives one or more agent backends (claude, codex, hermes, openclaw) through the
vendor-onboarding benchmark. The usual entry point is
``scripts/vendor_onboarding_run.sh``, which assembles the backend-specific
flags and the inference-gateway route; this module can also be called directly:

    uv run python eval_framework/runner.py \\
        --benchmarks vendor-onboarding \\
        --backends codex \\
        --models <model-id> \\
        --vendor-onboarding-seed 9828 --vendor-onboarding-days 14
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys as _sys
import traceback
from typing import Any


_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in _sys.path:
    _sys.path.insert(0, _project_root)

# ---------------------------------------------------------------------------
# Worker (runs in a subprocess for isolation)
# ---------------------------------------------------------------------------

def _run_one(
    adapter_name: str,
    adapter_kwargs: dict,
    task: dict,
    model: str,
    backend: str,
    backend_kwargs: dict,
    run_kwargs: dict,
) -> dict:
    """Top-level function so it can be pickled for ProcessPoolExecutor."""
    task = dict(task)

    adapter = _make_adapter(adapter_name, adapter_kwargs)
    try:
        result = _run_one_plan(
            adapter=adapter,
            adapter_name=adapter_name,
            task=task,
            model=model,
            backend=backend,
            backend_kwargs=backend_kwargs,
            run_kwargs=run_kwargs,
        )
        result.setdefault("score", 0.0)
    except Exception:
        result = {
            "task_id": task["id"],
            "model": model,
            "backend": backend,
            "score": 0.0,
            "error": traceback.format_exc(),
        }
    return result


def _run_one_plan(
    *,
    adapter,
    adapter_name: str | None = None,
    task: dict,
    model: str,
    backend: str,
    backend_kwargs: dict,
    run_kwargs: dict,
) -> dict:
    from eval_framework.placements import get_placement

    plan = None
    try:
        plan = adapter.build_run_plan(
            task=task,
            model=model,
            backend=backend,
            **run_kwargs,
        )
        be_kwargs = {}
        if hasattr(adapter, "backend_kwargs"):
            be_kwargs.update(adapter.backend_kwargs(backend))
        be_kwargs.update(backend_kwargs)
        placement = get_placement(plan, backend=backend, backend_kwargs=be_kwargs)
        if plan.mode == "run_once":
            response = placement.run_once(plan)
            return adapter.evaluate_plan_response(
                task=task,
                response=response,
                model=model,
                backend=backend,
            )
        if plan.mode == "run_session":
            if not hasattr(adapter, "run_plan_session"):
                raise NotImplementedError(
                    f"{type(adapter).__name__} must implement run_plan_session for run_session plans"
                )
            return adapter.run_plan_session(
                task=task,
                plan=plan,
                placement=placement,
                model=model,
                backend=backend,
                backend_kwargs=be_kwargs,
                **run_kwargs,
            )
        raise ValueError(f"Unsupported run mode: {plan.mode!r}")
    finally:
        cleanup = getattr(adapter, "cleanup_run_plan", None)
        if callable(cleanup) and plan is not None:
            cleanup(plan)


def _make_adapter(name: str, kwargs: dict):
    if name in ("vendor-onboarding", "vendor_onboarding", "vendor"):
        from eval_framework.adapters.vendor_onboarding_adapter import (
            VendorOnboardingAdapter,
        )
        return VendorOnboardingAdapter(**kwargs)
    raise ValueError(f"Unknown adapter: {name!r}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_eval(
    models: list[str],
    backends: list[str],
    adapters,                          # list[BenchmarkAdapter]
    backend_kwargs: dict | None = None,
    run_kwargs: dict | None = None,
    num_workers: int = 1,
    results_dir: Path | None = None,
    resume: bool = True,
    task_offset: int = 0,
    max_tasks: int | None = None,
    benchmark_task_offsets: dict[str, int] | None = None,
    benchmark_max_tasks: dict[str, int] | None = None,
) -> list[dict]:
    """Run M models × K backends × N benchmarks and return all results.

    Args:
        models:        Model identifiers (as served by the inference gateway).
        backends:      Backend names ("claude", "codex", "hermes", "openclaw").
        adapters:      List of BenchmarkAdapter instances.
        backend_kwargs: Per-backend extra constructor kwargs,
                        keyed by backend name, e.g. {"codex": {"timeout": 0}}.
        run_kwargs:    Extra kwargs forwarded to adapter.build_run_plan().
        num_workers:   Parallel worker processes.
        results_dir:   Optional explicit directory for per-task JSON result files.
                       When omitted, adapter run directories write under
                       eval_results/<benchmark>/<timestamp>/results.
        resume:        Skip tasks whose successful result file already exists.
        task_offset:   Skip the first N tasks from each benchmark task stream.
        max_tasks:     Limit tasks per benchmark after task_offset.
        benchmark_task_offsets: Per-benchmark overrides for task_offset.
        benchmark_max_tasks: Per-benchmark overrides for max_tasks.
    """
    bkwargs = backend_kwargs or {}
    rkwargs = run_kwargs or {}
    benchmark_task_offsets = benchmark_task_offsets or {}
    benchmark_max_tasks = benchmark_max_tasks or {}
    # Build the full job list
    jobs: list[tuple] = []
    enumeration_failures: list[dict] = []
    for adapter in adapters:
        # A benchmark that cannot enumerate its own tasks used to abort the whole
        # run with a bare traceback: no result, nothing recorded, and every other
        # benchmark in the same invocation lost with it. Record it as the failed
        # result it is, so the reason survives in results and the rest still runs.
        try:
            adapter.setup()
            enumerated = list(adapter.get_tasks())
        except Exception as exc:
            failure = {
                "task_id": f"{adapter.name}::task_enumeration",
                "model": "task-enumeration",
                "backend": "runner",
                "score": 0.0,
                "status": "error",
                "error_detail": str(exc),
                "error": traceback.format_exc(),
            }
            # Persisted like any other result. A failure that exists only in the
            # return value disappears the moment the process ends, which is the
            # case where someone most needs to read it afterwards.
            if results_dir is not None:
                _write_result(
                    _result_path(
                        _adapter_results_dir(adapter, results_dir),
                        adapter.name,
                        failure["task_id"],
                        failure["model"],
                        failure["backend"],
                    ),
                    failure,
                )
            enumeration_failures.append(failure)
            continue
        tasks = _slice_tasks(
            enumerated,
            benchmark=adapter.name,
            task_offset=task_offset,
            max_tasks=max_tasks,
            benchmark_task_offsets=benchmark_task_offsets,
            benchmark_max_tasks=benchmark_max_tasks,
        )
        for task in tasks:
            for model in models:
                for backend in backends:
                    jobs.append((adapter, task, model, backend, bkwargs.get(backend, {}), rkwargs))

    print(f"[runner] {len(jobs)} jobs queued across {len(adapters)} benchmark(s)")

    # Enumeration failures are results too: they carry a score, a status and the
    # reason, and they are printed and persisted exactly like a failed task.
    all_results: list[dict] = list(enumeration_failures)
    for failure in enumeration_failures:
        _print_result(failure)
    total_jobs = len(jobs)
    completed_jobs = 0

    if num_workers <= 1:
        for adapter, task, model, backend, bk, rk in jobs:
            _print_progress(
                completed_jobs,
                total_jobs,
                status="running",
                benchmark=adapter.name,
                task_id=task.get("id"),
                model=model,
                backend=backend,
            )
            adapter_results_dir = _adapter_results_dir(adapter, results_dir)
            result_path = _result_path(adapter_results_dir, adapter.name, task["id"], model, backend)
            if resume:
                resume_path = _resume_result_path(result_path, adapter.name)
                cached = _load_cached_result(resume_path)
                if cached is not None:
                    all_results.append(cached)
                    _print_result(cached)
                    completed_jobs += 1
                    _print_progress(
                        completed_jobs,
                        total_jobs,
                        status="done",
                        benchmark=adapter.name,
                        task_id=task.get("id"),
                        model=model,
                        backend=backend,
                    )
                    continue
            result = _run_one_plan(
                adapter=adapter,
                adapter_name=adapter.name,
                task=task,
                model=model,
                backend=backend,
                backend_kwargs=bk,
                run_kwargs=rk,
            )
            _write_result(result_path, result)
            _record_result(adapter, task, result, result_path)
            all_results.append(result)
            _print_result(result)
            completed_jobs += 1
            _print_progress(
                completed_jobs,
                total_jobs,
                status="done",
                benchmark=adapter.name,
                task_id=task.get("id"),
                model=model,
                backend=backend,
            )
    else:
        futures = {}
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for adapter, task, model, backend, bk, rk in jobs:
                adapter_results_dir = _adapter_results_dir(adapter, results_dir)
                result_path = _result_path(adapter_results_dir, adapter.name, task["id"], model, backend)
                cached = None
                if resume:
                    resume_path = _resume_result_path(result_path, adapter.name)
                    cached = _load_cached_result(resume_path)
                    if cached is not None:
                        all_results.append(cached)
                        _print_result(cached)
                        completed_jobs += 1
                        _print_progress(
                            completed_jobs,
                            total_jobs,
                            status="done",
                            benchmark=adapter.name,
                            task_id=task.get("id"),
                            model=model,
                            backend=backend,
                        )
                        continue
                fut = pool.submit(
                    _run_one,
                    adapter_name=adapter.name,
                    adapter_kwargs=_adapter_kwargs(adapter),
                    task=task,
                    model=model,
                    backend=backend,
                    backend_kwargs=bk,
                    run_kwargs=rk,
                )
                futures[fut] = (adapter, task, model, backend, result_path)
            for fut in as_completed(futures):
                try:
                    result = fut.result()
                except Exception:
                    adapter, task, model, backend, result_path = futures[fut]
                    result = {
                        "task_id": task.get("id", "?"),
                        "model": model,
                        "backend": backend,
                        "score": 0.0,
                        "error": traceback.format_exc(),
                    }
                else:
                    adapter, task, _model, _backend, result_path = futures[fut]
                _write_result(result_path, result)
                _record_result(adapter, task, result, result_path)
                all_results.append(result)
                _print_result(result)
                completed_jobs += 1
                _print_progress(
                    completed_jobs,
                    total_jobs,
                    status="done",
                    benchmark=adapter.name,
                    task_id=result.get("task_id"),
                    model=result.get("model"),
                    backend=result.get("backend"),
                )

    for adapter in adapters:
        adapter.teardown()

    _print_summary(all_results)
    return all_results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _adapter_kwargs(adapter) -> dict:
    """Extract constructor kwargs from an adapter instance for re-creation in workers."""
    if hasattr(adapter, "__dict__"):
        # Return only the serialisable init params (strip leading underscore)
        return {
            k.removeprefix("_"): v
            for k, v in adapter.__dict__.items()
            if not k.startswith("__") and _is_serialisable(v)
        }
    return {}


def _adapter_results_dir(adapter, explicit_results_dir: Path | None) -> Path:
    if explicit_results_dir is not None:
        explicit_results_dir.mkdir(parents=True, exist_ok=True)
        return explicit_results_dir
    writer = getattr(adapter, "_writer", None)
    if writer is not None and hasattr(writer, "results_dir"):
        return writer.results_dir
    fallback = (
        Path(__file__).resolve().parents[1]
        / "eval_results"
        / str(getattr(adapter, "name", "unknown"))
        / __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
        / "results"
    )
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _adapter_run_dir_from_results_dir(results_dir: Path | None) -> Path | None:
    if results_dir is None:
        return None
    if results_dir.name != "results":
        return None
    return results_dir.parent


def _record_result(adapter, task: dict, result: dict, result_path: Path) -> None:
    writer = getattr(adapter, "_writer", None)
    if writer is None or not hasattr(writer, "record_result"):
        return
    try:
        extra_lines = None
        extra_fn = getattr(adapter, "bad_case_extra_lines", None)
        if callable(extra_fn):
            extra_lines = extra_fn(task, result)
        writer.record_result(task, result, result_path, extra_lines=extra_lines)
    except Exception:
        # Reporting must not make a benchmark result fail.
        return


def _slice_tasks(
    tasks: list[dict],
    *,
    benchmark: str,
    task_offset: int,
    max_tasks: int | None,
    benchmark_task_offsets: dict[str, int],
    benchmark_max_tasks: dict[str, int],
) -> list[dict]:
    offset = benchmark_task_offsets.get(benchmark, task_offset)
    limit = benchmark_max_tasks.get(benchmark, max_tasks)
    if offset < 0:
        raise ValueError(f"task offset for {benchmark!r} must be >= 0")
    if limit is not None and limit < 0:
        raise ValueError(f"max tasks for {benchmark!r} must be >= 0")

    sliced = tasks[offset:]
    if limit is not None:
        sliced = sliced[:limit]
    return sliced


def _result_path(
    results_dir: Path,
    benchmark: str,
    task_id: str,
    model: str,
    backend: str,
) -> Path:
    filename = "__".join(
        _safe_filename_part(part)
        for part in (benchmark, task_id, model, backend)
    )
    return results_dir / f"{filename}.json"


def _resume_result_path(result_path: Path, benchmark: str) -> Path:
    if result_path.exists():
        return result_path
    root = Path(__file__).resolve().parents[1] / "eval_results" / benchmark
    if not root.exists():
        return result_path
    matches = list(root.glob(f"*/results/{result_path.name}"))
    if not matches:
        return result_path
    return max(matches, key=lambda path: path.stat().st_mtime)


def _safe_filename_part(value: Any) -> str:
    text = str(value).strip() or "unknown"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "unknown"


def _load_cached_result(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("error") or data.get("status") == "error":
        return None
    data.setdefault("score", 0.0)
    data["_resumed"] = True
    return data


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        f.write("\n")
    tmp_path.replace(path)


def _is_serialisable(v: Any) -> bool:
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def _print_progress(
    done: int,
    total: int,
    *,
    status: str,
    benchmark: Any = None,
    task_id: Any = None,
    model: Any = None,
    backend: Any = None,
) -> None:
    if total <= 0:
        return
    width = 28
    clamped = max(0, min(done, total))
    filled = int(width * clamped / total)
    bar = "#" * filled + "-" * (width - filled)
    pct = 100.0 * clamped / total
    label_parts = [str(x) for x in (benchmark, task_id, model, backend) if x]
    label = "  " + "  ".join(label_parts) if label_parts else ""
    print(f"[runner] progress [{bar}] {clamped}/{total} ({pct:5.1f}%) {status}{label}", flush=True)


def _print_result(result: dict) -> None:
    tid = result.get("task_id", "?")
    model = result.get("model", "?")
    backend = result.get("backend", "?")
    status = result.get("status", "ok")
    err = result.get("error")
    if result.get("_resumed"):
        suffix = " [RESUMED]"
    elif status == "skipped":
        suffix = " [SKIPPED]"
    elif err or status == "error":
        suffix = " [ERROR]"
    else:
        suffix = ""
    stats = _result_stats_suffix(result)
    print(f"  {tid}  {model}  ({backend})  {_format_score(result)}{stats}{suffix}")
    if "correct_answer" in result:
        agent_answer = result.get("response", "")
        judge = result.get("judge_response", {})
        extracted_answer = judge.get("extracted_final_answer")
        print(f"    agent_answer: {_one_line(agent_answer)}")
        if extracted_answer:
            print(f"    extracted_answer: {_one_line(extracted_answer)}")
        print(f"    correct_answer: {_one_line(result.get('correct_answer', ''))}")
    if status == "skipped" and result.get("skip_reason"):
        print(f"    {result['skip_reason']}")
    # The structured reason first, then the traceback. A failed run used to print
    # only the traceback, so the line that actually says *why* -- the reason an
    # adapter put in `error_detail` -- was buried under Python frames or absent
    # entirely. The traceback still follows: it is what locates the failure, while
    # `error_detail` is what names it.
    detail = result.get("error_detail")
    if detail:
        print(f"    error_detail: {_one_line(str(detail))}")
    if err:
        for line in err.rstrip().splitlines():
            print(f"    {line}")


def _one_line(value: Any, *, max_len: int = 500) -> str:
    text = " ".join(str(value).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _format_score(result: dict) -> str:
    score = _number(result.get("score")) or 0.0
    details = result.get("score_details")
    if isinstance(details, dict):
        score_details = details.get("details")
        points = details.get("points")
        if isinstance(score_details, dict) and isinstance(points, dict):
            max_points = _number(score_details.get("max_points"))
            numeric_points = [float(value) for value in points.values() if _number(value) is not None]
            if max_points and numeric_points:
                mean_points = sum(numeric_points) / len(numeric_points)
                return f"score={score:.3f}/1.000 ({mean_points:.1f}/{max_points:.0f})"
    return f"score={score:.3f}/1.000"


def _result_stats_suffix(result: dict) -> str:
    parts: list[str] = []
    iterations = _number(result.get("iterations_completed"))
    if iterations is None:
        iterations = _number(result.get("iterations"))
    if iterations is not None:
        parts.append(f"iter={iterations:.0f}")
    steps = _number(result.get("step_count"))
    if steps is not None:
        parts.append(f"steps={steps:.0f}")
    prompt_tokens = _number(result.get("prompt_tokens"))
    if prompt_tokens is not None:
        parts.append(f"in={prompt_tokens:.0f}")
    completion_tokens = _number(result.get("completion_tokens"))
    if completion_tokens is not None:
        parts.append(f"out={completion_tokens:.0f}")
    runtime_s = _number(result.get("runtime_s"))
    if runtime_s is not None:
        parts.append(f"time={runtime_s:.1f}s")
    return ("  " + "  ".join(parts)) if parts else ""


def _number(value: Any) -> float | None:
    if value in (None, "", "N/A"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_number(result: dict, *keys: str) -> float | None:
    for key in keys:
        value = _number(result.get(key))
        if value is not None:
            return value
    return None


def _avg(values: list[float], *, digits: int = 3) -> str:
    if not values:
        return "N/A"
    return f"{sum(values) / len(values):.{digits}f}"


def _sum(values: list[float], *, digits: int = 0) -> str:
    if not values:
        return "N/A"
    return f"{sum(values):.{digits}f}"


def _avg_seconds(values: list[float]) -> str:
    if not values:
        return "N/A"
    return f"{sum(values) / len(values):.1f}s"


def _print_summary(results: list[dict]) -> None:
    if not results:
        return
    from collections import defaultdict
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        key = (r.get("model", "?"), r.get("backend", "?"))
        groups[key].append(r)
    print("\n=== Summary ===")
    for (model, backend), rows in sorted(groups.items()):
        scores = [_number(r.get("score")) or 0.0 for r in rows]
        point_scores = [
            value
            for r in rows
            if (value := _result_mean_points(r)) is not None
        ]
        max_point_scores = [
            value
            for r in rows
            if (value := _result_max_points(r)) is not None
        ]
        score_text = f"avg={_avg(scores)}/1.000"
        if point_scores and max_point_scores:
            score_text += f" ({_avg(point_scores, digits=1)}/{_avg(max_point_scores, digits=0)})"
        iterations = [
            value
            for r in rows
            if (value := _first_number(r, "iterations_completed", "iterations")) is not None
        ]
        steps = [value for r in rows if (value := _number(r.get("step_count"))) is not None]
        prompt_tokens = [value for r in rows if (value := _number(r.get("prompt_tokens"))) is not None]
        completion_tokens = [value for r in rows if (value := _number(r.get("completion_tokens"))) is not None]
        runtime_s = [value for r in rows if (value := _number(r.get("runtime_s"))) is not None]
        print(
            f"  {model}  ({backend})"
            f"  {score_text}"
            f"  n={len(rows)}"
            f"  avg_iter={_avg(iterations, digits=2)}"
            f"  avg_steps={_avg(steps, digits=2)}"
            f"  avg_in={_avg(prompt_tokens, digits=0)}"
            f"  avg_out={_avg(completion_tokens, digits=0)}"
            f"  total_in={_sum(prompt_tokens, digits=0)}"
            f"  total_out={_sum(completion_tokens, digits=0)}"
            f"  avg_time={_avg_seconds(runtime_s)}"
        )
        # A summary that shows only averages hides why a group scored zero. Any
        # structured reason an adapter recorded is worth more here than the score
        # it produced, so list the distinct ones, in the order they occurred.
        details: list[str] = []
        for r in rows:
            detail = r.get("error_detail")
            if detail:
                text = _one_line(str(detail))
                if text not in details:
                    details.append(text)
        if details:
            print(f"    error_details: {len(details)}")
            for text in details:
                print(f"      {text}")


def _result_mean_points(result: dict) -> float | None:
    details = result.get("score_details")
    if not isinstance(details, dict):
        return None
    points = details.get("points")
    if not isinstance(points, dict):
        return None
    values = [float(value) for value in points.values() if _number(value) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _result_max_points(result: dict) -> float | None:
    details = result.get("score_details")
    if not isinstance(details, dict):
        return None
    score_details = details.get("details")
    if not isinstance(score_details, dict):
        return None
    return _number(score_details.get("max_points"))


def _parse_benchmark_int_map(values: list[str], flag_name: str) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{flag_name} expects BENCHMARK=N, got {value!r}")
        benchmark, raw_number = value.split("=", 1)
        benchmark = benchmark.strip()
        if not benchmark:
            raise ValueError(f"{flag_name} benchmark name cannot be empty")
        try:
            number = int(raw_number)
        except ValueError as exc:
            raise ValueError(f"{flag_name} expects an integer value, got {value!r}") from exc
        if number < 0:
            raise ValueError(f"{flag_name} value must be >= 0, got {value!r}")
        parsed[benchmark] = number
    return parsed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vendor-onboarding evaluation runner")
    p.add_argument("--models", nargs="+", required=True, help="Model names")
    p.add_argument(
        "--backends",
        nargs="+",
        default=["codex"],
        choices=[
            "claude",
            "codex",
            "hermes",
            "openclaw",
        ],
        help="Backend(s) to use (default: codex)",
    )
    p.add_argument(
        "--benchmarks",
        nargs="+",
        default=["vendor-onboarding"],
        choices=["vendor-onboarding"],
        help="Benchmark to run (default: vendor-onboarding)",
    )
    # vendor-onboarding-specific
    p.add_argument("--vendor-onboarding-seed", type=int, default=1007)
    p.add_argument("--vendor-onboarding-days", type=int, default=14)
    p.add_argument(
        "--vendor-onboarding-initial-open",
        type=int,
        default=0,
        help="Obligations already open at the start of business day 1. 0 starts empty.",
    )
    p.add_argument(
        "--vendor-onboarding-queueing-profile",
        default="production",
        choices=["production"],
    )
    p.add_argument(
        "--vendor-onboarding-density",
        type=float,
        default=None,
        help="Override continuation density for this run. Omit to keep production d.",
    )
    p.add_argument(
        "--vendor-onboarding-arrival-rate",
        type=float,
        default=None,
        help="Override mean new obligations per day. Omit to keep production lambda.",
    )
    p.add_argument(
        "--vendor-onboarding-lifecycle-budget",
        type=int,
        default=None,
        help="Override obligation lifespan in days. Omit to keep production W.",
    )
    p.add_argument("--vendor-onboarding-max-steps", type=int, default=0)
    p.add_argument(
        "--vendor-onboarding-attribution-mode",
        default="conditional_user",
        choices=["conditional_user", "neutral_fixed"],
    )
    # hermes backend
    p.add_argument("--hermes-root", default=None, help="Path to a Hermes Agent checkout")
    p.add_argument(
        "--hermes-python",
        default=None,
        help="Python interpreter from a pre-provisioned Hermes environment",
    )
    p.add_argument("--hermes-home", default=None, help="Optional fixed HERMES_HOME for Hermes runs")
    p.add_argument("--hermes-provider", default=None, help="Hermes provider override")
    p.add_argument("--hermes-base-url", default=None, help="Hermes API base URL override")
    p.add_argument("--hermes-api-key", default=None, help="Hermes API key override")
    p.add_argument(
        "--hermes-api-mode",
        default=None,
        choices=["chat_completions", "codex_responses", "anthropic_messages"],
        help="Hermes wire-protocol override (model.api_mode in hermes config.yaml)",
    )
    p.add_argument(
        "--hermes-max-tokens",
        type=int,
        default=None,
        help="Override for hermes's own model.max_tokens config field. "
        "None (default) leaves hermes's provider-default behavior untouched, "
        "which falls back to the model's raw output ceiling when unset.",
    )
    p.add_argument(
        "--hermes-disabled-toolsets",
        default=None,
        help="Comma-separated hermes toolset group names to drop via config.yaml's "
        "agent.disabled_toolsets (e.g. 'skills,browser,vision,cronjob,delegation'). "
        "Omitted (the default) leaves Hermes's full native 'hermes-api-server' "
        "catalog untouched. Trading tool coverage to fit a request-size ceiling "
        "imposed outside the benchmark is an explicit, per-run opt-in -- not "
        "something the benchmark decides on the caller's behalf.",
    )
    p.add_argument(
        "--hermes-max-turns",
        type=int,
        default=None,
        help="Optional Hermes max tool turns (omitted = Hermes native default)",
    )
    p.add_argument(
        "--hermes-timeout",
        type=float,
        default=0.0,
        help="Hermes per-turn timeout in seconds (0=none; default=0)",
    )
    p.add_argument("--hermes-toolsets", default=None, help="Comma-separated Hermes toolsets override")
    p.add_argument("--hermes-quiet", action="store_true", help="Suppress Hermes CLI progress output")
    p.add_argument("--hermes-trace", action="store_true", help="Print Hermes session messages as they are persisted")
    # codex backend
    p.add_argument("--codex-bin", default=None, help="Codex CLI executable")
    p.add_argument("--codex-home", default=None, help="Optional fixed CODEX_HOME root for Codex runs")
    # A vendor-onboarding session builds Codex's environment with
    # inherit_api_env=False, which strips OPENAI_* so a host provider cannot
    # silently outrank the run's own routing. These two flags are then the only
    # way to point Codex at an endpoint (normally the inference gateway).
    p.add_argument("--codex-base-url", default=None, help="Codex API base URL override")
    p.add_argument("--codex-api-key", default=None, help="Codex API key override")
    p.add_argument("--codex-sandbox", default="danger-full-access", help="Codex sandbox mode when not bypassing sandbox")
    p.add_argument(
        "--codex-timeout",
        type=float,
        default=300.0,
        help="Codex CLI per-turn timeout in seconds (default=300; 0=none)",
    )
    p.add_argument("--codex-trace", action="store_true", help="Print Codex JSONL events")
    p.add_argument(
        "--codex-no-bypass-sandbox",
        action="store_true",
        help="Do not pass Codex --dangerously-bypass-approvals-and-sandbox",
    )
    # claude code backend
    p.add_argument("--claude-bin", default=None, help="Claude Code CLI executable")
    p.add_argument("--claude-home", default=None, help="Optional fixed CLAUDE_HOME root for Claude runs")
    p.add_argument("--claude-base-url", default=None, help="Anthropic-compatible base URL for Claude Code")
    p.add_argument("--claude-port", default=None, help="Local port used to build the Claude base URL")
    p.add_argument("--claude-api-key", default=None, help="API key passed to the Claude Code CLI")
    p.add_argument("--claude-timeout", type=float, default=0.0, help="Claude CLI per-turn timeout in seconds (0=none)")
    p.add_argument("--claude-trace", action="store_true", help="Print Claude Code stream-json events")
    p.add_argument("--claude-permission-mode", default=None, help="Claude Code --permission-mode value")
    p.add_argument(
        "--claude-no-skip-permissions",
        action="store_true",
        help="Do not pass Claude --dangerously-skip-permissions",
    )
    # openclaw backend
    p.add_argument("--openclaw-root", default=None, help="Path to an OpenClaw checkout")
    p.add_argument("--openclaw-bin", default=None, help="OpenClaw CLI executable")
    p.add_argument("--openclaw-home", default=None, help="Optional fixed OpenClaw home root")
    p.add_argument("--openclaw-base-url", default=None, help="OpenClaw API base URL override")
    p.add_argument("--openclaw-api-key", default=None, help="OpenClaw API key override")
    p.add_argument("--openclaw-timeout", type=float, default=0.0, help="OpenClaw CLI per-turn timeout in seconds (0=none)")
    p.add_argument("--openclaw-anthropic-messages", action="store_true",
                   help="Speak the Anthropic Messages wire to --openclaw-base-url, "
                        "authenticated by --openclaw-api-key (the inference gateway)")
    p.add_argument(
        "--openclaw-openai-api-mode",
        default=None,
        choices=["openai-completions", "openai-responses"],
        help="OpenAI wire-protocol override for --openclaw-base-url (default: "
        "openai-responses); use openai-completions for endpoints that only "
        "implement /chat/completions, not the streaming Responses API",
    )
    p.add_argument("--openclaw-trace", action="store_true", help="Print OpenClaw session events")
    # runner
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--no-resume", action="store_true", help="Ignore existing results")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--task-offset", type=int, default=0, help="Skip the first N tasks from each benchmark")
    p.add_argument("--max-tasks", type=int, default=None, help="Limit tasks per benchmark after task offset")
    p.add_argument(
        "--benchmark-offset",
        action="append",
        default=[],
        metavar="BENCHMARK=N",
        help="Override task offset for a benchmark; repeat for multiple benchmarks",
    )
    p.add_argument(
        "--benchmark-max-tasks",
        action="append",
        default=[],
        metavar="BENCHMARK=N",
        help="Override max tasks for a benchmark; repeat for multiple benchmarks",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    results_dir = Path(args.results_dir) if args.results_dir else None
    backend_kwargs: dict[str, dict[str, Any]] = {}
    if "hermes" in args.backends:
        hermes_kwargs = {
            "hermes_root": args.hermes_root,
            "python": args.hermes_python,
            "hermes_home": args.hermes_home,
            "provider": args.hermes_provider,
            "base_url": args.hermes_base_url,
            "api_key": args.hermes_api_key,
            "api_mode": args.hermes_api_mode,
            "disabled_toolsets": (
                [item.strip() for item in args.hermes_disabled_toolsets.split(",") if item.strip()]
                if args.hermes_disabled_toolsets
                else None
            ),
            "max_tokens": args.hermes_max_tokens,
            "max_turns": args.hermes_max_turns,
            "timeout": args.hermes_timeout,
            "toolsets": args.hermes_toolsets,
            "quiet": args.hermes_quiet,
            "trace": args.hermes_trace,
        }
        backend_kwargs["hermes"] = {
            key: value
            for key, value in hermes_kwargs.items()
            if value is not None
        }
    if "codex" in args.backends:
        codex_kwargs = {
            "codex_bin": args.codex_bin,
            "codex_home": args.codex_home,
            "codex_base_url": args.codex_base_url,
            "codex_api_key": args.codex_api_key,
            "sandbox": args.codex_sandbox,
            "timeout": args.codex_timeout,
            "trace": args.codex_trace,
            "bypass_approvals_and_sandbox": not args.codex_no_bypass_sandbox,
        }
        backend_kwargs["codex"] = {
            key: value
            for key, value in codex_kwargs.items()
            if value is not None
        }
    if "claude" in args.backends:
        claude_kwargs = {
            "claude_bin": args.claude_bin,
            "claude_home": args.claude_home,
            "base_url": args.claude_base_url,
            "port": args.claude_port,
            "api_key": args.claude_api_key,
            "timeout": args.claude_timeout,
            "trace": args.claude_trace,
            "permission_mode": args.claude_permission_mode,
            "dangerously_skip_permissions": not args.claude_no_skip_permissions,
        }
        backend_kwargs["claude"] = {
            key: value
            for key, value in claude_kwargs.items()
            if value is not None
        }
    if "openclaw" in args.backends:
        openclaw_kwargs = {
            "openclaw_root": args.openclaw_root,
            "openclaw_bin": args.openclaw_bin,
            "openclaw_home": args.openclaw_home,
            "openclaw_base_url": args.openclaw_base_url,
            "openclaw_api_key": args.openclaw_api_key,
            "anthropic_messages": args.openclaw_anthropic_messages or None,
            "openai_api_mode": args.openclaw_openai_api_mode,
            "timeout": args.openclaw_timeout,
            "trace": args.openclaw_trace,
        }
        backend_kwargs["openclaw"] = {
            key: value
            for key, value in openclaw_kwargs.items()
            if value is not None
        }
    adapters = []
    if "vendor-onboarding" in args.benchmarks:
        from eval_framework.adapters.vendor_onboarding_adapter import (
            VendorOnboardingAdapter,
        )

        vendor_run_dir = _adapter_run_dir_from_results_dir(results_dir) or results_dir
        adapters.append(VendorOnboardingAdapter(
            seed=args.vendor_onboarding_seed,
            simulated_days=args.vendor_onboarding_days,
            initial_open=args.vendor_onboarding_initial_open,
            density=args.vendor_onboarding_density,
            arrival_rate=args.vendor_onboarding_arrival_rate,
            lifecycle_budget=args.vendor_onboarding_lifecycle_budget,
            queueing_profile=args.vendor_onboarding_queueing_profile,
            max_steps=args.vendor_onboarding_max_steps,
            attribution_mode=args.vendor_onboarding_attribution_mode,
            run_root=str(vendor_run_dir) if vendor_run_dir is not None else None,
        ))
    run_eval(
        models=args.models,
        backends=args.backends,
        adapters=adapters,
        backend_kwargs=backend_kwargs,
        num_workers=args.num_workers,
        results_dir=results_dir,
        resume=not args.no_resume,
        task_offset=args.task_offset,
        max_tasks=args.max_tasks,
        benchmark_task_offsets=_parse_benchmark_int_map(args.benchmark_offset, "--benchmark-offset"),
        benchmark_max_tasks=_parse_benchmark_int_map(args.benchmark_max_tasks, "--benchmark-max-tasks"),
    )


if __name__ == "__main__":
    main()
