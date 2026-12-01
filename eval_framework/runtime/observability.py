"""Durable, backend-neutral turn observability artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any
from urllib.parse import urlsplit


TURN_OBSERVABILITY_SCHEMA_VERSION = 1
PROVENANCE_SCHEMA_VERSION = 1
_HASH_SIZE_LIMIT_BYTES = 64 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    """Replace a small run artifact without exposing a half-written JSON file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(content, encoding=encoding)
        temporary.replace(destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_write_json(path: Path, payload: object) -> None:
    atomic_write_text(
        Path(path),
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
    )


def atomic_copy_file(source: Path, destination: Path) -> bool:
    """Copy a runtime artifact without exposing a half-written destination."""

    source = Path(source)
    destination = Path(destination)
    try:
        if source.resolve() == destination.resolve():
            return False
    except OSError:
        pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    except OSError:
        return False
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return True


def preserve_runtime_files(
    *,
    run_root: Path,
    category: str,
    source_root: Path,
    patterns: tuple[str, ...],
) -> list[str]:
    """Mirror selected native runtime files into the durable run directory.

    Backend homes intentionally live outside the result tree so an agent cannot
    enumerate evaluator artifacts.  This is the explicit export boundary that
    makes native transcripts available after the runtime is cleaned up.
    """

    source_root = Path(source_root)
    copied: list[str] = []
    for pattern in patterns:
        candidates = (
            source_root.glob(pattern)
            if any(char in pattern for char in "*?[")
            else (source_root / pattern,)
        )
        for source in candidates:
            if not source.is_file():
                continue
            try:
                relative = source.relative_to(source_root)
            except ValueError:
                continue
            destination = Path(run_root) / category / relative
            if atomic_copy_file(source, destination):
                copied.append(str(destination.relative_to(run_root)))
    return sorted(set(copied))


def _command_version(command: str | None) -> str | None:
    if not command:
        return None
    try:
        result = subprocess.run(
            [command, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    output = (result.stdout or result.stderr).strip().splitlines()
    return output[0].strip() if output else None


def _git_revision(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    revision = result.stdout.strip()
    return revision or None


def _git_dirty(path: Path) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def _safe_url(value: object) -> str | None:
    """Keep route identity while never persisting query credentials/userinfo."""

    if not isinstance(value, str) or not value.strip():
        return None
    parsed = urlsplit(value.strip())
    if not parsed.scheme or not parsed.netloc:
        return None
    host = parsed.hostname or parsed.netloc
    try:
        port = parsed.port
    except ValueError:
        # Keep a malformed route identifiable without persisting the original
        # netloc, which may contain credentials or other sensitive material.
        port = None
    if port is not None:
        host = f"{host}:{port}"
    return f"{parsed.scheme}://{host}{parsed.path}".rstrip("/")


def _sha256(path: Path) -> str | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size > _HASH_SIZE_LIMIT_BYTES:
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _inventory_record(run_root: Path, relative_path: str) -> dict[str, Any]:
    path = run_root / relative_path
    try:
        stat = path.stat()
    except OSError:
        return {
            "path": relative_path,
            "exists": False,
            "bytes": None,
            "sha256": None,
        }
    return {
        "path": relative_path,
        "exists": path.is_file(),
        "bytes": stat.st_size if path.is_file() else None,
        "sha256": _sha256(path) if path.is_file() else None,
    }


def _inventory_paths(run_root: Path, pattern: str) -> list[str]:
    if any(char in pattern for char in "*?["):
        return sorted(
            str(item.relative_to(run_root))
            for item in run_root.glob(pattern)
            if item.is_file()
        )
    return [pattern]


def _artifact_inventory(run_root: Path, backend: str) -> dict[str, Any]:
    """Index actual files while retaining expected paths for partial runs."""

    expected: dict[str, tuple[str, ...]] = {
        "result": ("result.json",),
        "hidden_truth": ("hidden_truth.json",),
        "run_config": ("run_config.json",),
        "prompt": ("prompt.txt",),
        "analysis": (
            "analysis/run_report_data.json",
            "analysis/daily_metrics.csv",
            "analysis/action_depth_cells.csv",
            "analysis/pareto_points.csv",
            "analysis/run_manifest.json",
            "analysis/run_report.html",
        ),
        "run_timing": ("run_timing.json",),
        "provider_health": ("provider_health.json",),
        "report_attempts": ("report_attempts.json",),
        "submissions_checkpoint": ("submissions_partial.json",),
        "slot_deliveries": ("slot_deliveries.json",),
        "revealed_events": ("revealed_events.json",),
        "delivered_messages": ("delivered_messages.json",),
        "transition_attributions": ("transition_attributions.json",),
        "outbound_captures": ("outbound_captures.json",),
        "report_replies": ("report_replies.json",),
        "turns": (f"trajectory/{backend}/turn-*.json",),
        "native_session_ids": (".native_session_ids.json",),
        "workspace_manifest": ("trajectory/workspace_manifest.json",),
        "token_samples": ("telemetry/token_samples.jsonl",),
        "token_samples_raw_backup": ("telemetry/token_samples.raw.jsonl",),
        "context_compactions": ("telemetry/context_compactions.jsonl",),
        "daily_telemetry": ("telemetry/daily_summary.json",),
        "token_trajectory": ("telemetry/token_trajectory.html",),
        "runtime_logs": (
            "claude_runtime/**/*",
            "codex_runtime/**/*",
            "openclaw_runtime/**/*",
            "hermes_runtime/**/*",
        ),
    }
    inventory: dict[str, Any] = {}
    for name, patterns in expected.items():
        paths: list[str] = []
        for pattern in patterns:
            paths.extend(_inventory_paths(run_root, pattern))
        unique_paths = list(dict.fromkeys(paths))
        inventory[name] = {
            "expected": list(patterns),
            "files": [_inventory_record(run_root, path) for path in unique_paths],
        }
    return inventory


def turn_artifact_stats(run_root: Path, backend: str) -> dict[str, Any]:
    """Read the durable normalized turn index for count and active duration.

    The normalized CLI turn files include failed and retried attempts.  Using
    them for timing prevents a retry from disappearing from active-time totals
    merely because the provider-health record stores the final logical turn.
    """

    paths = sorted((Path(run_root) / "trajectory" / backend).glob("turn-*.json"))
    duration_s = 0.0
    duration_count = 0
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        value = payload.get("duration_s") if isinstance(payload, dict) else None
        if isinstance(value, (int, float)) and value >= 0:
            duration_s += float(value)
            duration_count += 1
    return {
        "count": len(paths),
        "duration_s": duration_s if duration_count else None,
        "duration_count": duration_count,
    }


def runtime_provenance(
    *,
    backend: str,
    model: str,
    run_root: Path,
    contract_version: str | None = None,
) -> dict[str, Any]:
    """Capture reproducibility metadata without credentials or prompt content."""

    repo_root = Path(__file__).resolve().parents[2]
    lock: dict[str, Any] = {}
    lock_path = repo_root / "baselines.lock.json"
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass

    entries = lock.get("baselines", {}) if isinstance(lock, dict) else {}
    lock_backend = backend
    entry = entries.get(lock_backend, {}) if isinstance(entries, dict) else {}
    source_revision = None
    source_path = None
    if isinstance(entry, dict):
        relative = entry.get("directory")
        if isinstance(relative, str):
            candidate = repo_root / ".runtime" / "baselines" / relative
            source_path = f".runtime/baselines/{relative}" if candidate.is_dir() else None
            if candidate.is_dir():
                source_revision = _git_revision(candidate)

    cli_specs = {
        "codex": os.environ.get("CODEX_BIN") or shutil.which("codex"),
        "claude": os.environ.get("CLAUDE_BIN") or shutil.which("claude"),
    }
    cli = {
        name: {
            "path": path,
            "version": _command_version(path),
        }
        for name, path in cli_specs.items()
    }
    requested = lock.get("harness_versions", {}) if isinstance(lock, dict) else {}
    runtime_images = lock.get("runtime_images", {}) if isinstance(lock, dict) else {}
    harness_packages = lock.get("harness_packages", {}) if isinstance(lock, dict) else {}
    requested_key = {
        "codex": "codex-cli",
        "claude": "claude-code",
        "openclaw": "openclaw",
        "hermes": "hermes-agent",
    }.get(backend, backend)
    selected_cli_name = {"codex": "codex", "claude": "claude"}.get(backend)
    observed_harness_version = (
        cli.get(selected_cli_name, {}).get("version")
        if selected_cli_name is not None
        else (entry.get("version") if isinstance(entry, dict) else None)
    )
    route = os.environ.get("VENDOR_ROUTE") or "gateway"
    provider = (
        os.environ.get("VENDOR_PROVIDER")
        or os.environ.get("HERMES_PROVIDER")
        or os.environ.get("OPENCLAW_PROVIDER")
        or os.environ.get("CLAUDE_PROVIDER")
        or os.environ.get("CODEX_PROVIDER")
    )
    gateway_url = (
        os.environ.get("VENDOR_GATEWAY_URL")
        or os.environ.get("GATEWAY_URL")
    )
    # Wire protocol each harness speaks to the inference gateway.
    wire_protocol = {
        "codex": "openai-responses",
        "claude": "anthropic-messages",
        "openclaw": "openai-responses",
        "hermes": "openai-responses",
    }.get(backend)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "benchmark": {
            "repository_revision": _git_revision(repo_root),
            "repository_dirty": _git_dirty(repo_root),
            "run_id": run_root.parent.name,
            "run_root": run_root.name,
        },
        "backend": backend,
        "model": model,
        "contract_version": contract_version,
        "requested_harness_version": (
            requested.get(requested_key)
            if isinstance(requested, dict)
            else None
        ),
        "observed_harness_version": observed_harness_version,
        "runtime_image": (
            runtime_images.get(lock_backend)
            if isinstance(runtime_images, dict)
            else None
        ),
        "harness_package": (
            harness_packages.get(lock_backend)
            if isinstance(harness_packages, dict)
            else None
        ),
        "source": {
            "revision": source_revision or (entry.get("revision") if isinstance(entry, dict) else None),
            "locked_revision": entry.get("revision") if isinstance(entry, dict) else None,
            "dirty": _git_dirty(repo_root / ".runtime" / "baselines" / entry["directory"])
            if isinstance(entry, dict) and isinstance(entry.get("directory"), str)
            else None,
            "path": source_path,
            "locked_version": entry.get("version") if isinstance(entry, dict) else None,
        },
        "cli": cli,
        "route": route,
        "provider": provider,
        "wire_protocol": wire_protocol,
        "gateway_url": _safe_url(gateway_url),
        "runtime": {
            "containerized": Path("/.dockerenv").is_file(),
            "python": _command_version(shutil.which("python3")),
            "node": _command_version(shutil.which("node")),
        },
    }


def persist_trajectory_manifest(
    *,
    run_root: Path,
    provenance: dict[str, Any],
    complete: bool,
    observed_through_day: int,
) -> Path:
    """Write a small, credential-free index next to all raw trajectory files."""

    destination = Path(run_root) / "trajectory" / "manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "inventory_schema_version": 1,
        "updated_at": utc_now(),
        "complete": complete,
        "observed_through_day": observed_through_day,
        "provenance": provenance,
        "files": {
            "result": "result.json",
            "hidden_truth": "hidden_truth.json",
            "run_config": "run_config.json",
            "prompt": "prompt.txt",
            "analysis": "analysis/",
            "run_timing": "run_timing.json",
            "provider_health": "provider_health.json",
            "report_attempts": "report_attempts.json",
            "submissions_checkpoint": "submissions_partial.json",
            "slot_deliveries": "slot_deliveries.json",
            "revealed_events": "revealed_events.json",
            "delivered_messages": "delivered_messages.json",
            "transition_attributions": "transition_attributions.json",
            "outbound_captures": "outbound_captures.json",
            "report_replies": "report_replies.json",
            "turns": "trajectory/<backend>/turn-*.json",
            "native_session_ids": ".native_session_ids.json",
            "workspace_manifest": "trajectory/workspace_manifest.json",
            "token_samples": "telemetry/token_samples.jsonl",
            "token_samples_raw_backup": "telemetry/token_samples.raw.jsonl",
            "context_compactions": "telemetry/context_compactions.jsonl",
            "daily_telemetry": "telemetry/daily_summary.json",
            "token_trajectory": "telemetry/token_trajectory.html",
            "hermes_runtime": "hermes_runtime/",
            "openclaw_runtime": "openclaw_runtime/",
            "claude_runtime": "claude_runtime/",
            "codex_runtime": "codex_runtime/",
            "runtime_logs": "<backend-specific runtime logs>",
        },
        "artifact_inventory": _artifact_inventory(
            Path(run_root), str(provenance.get("backend") or "unknown")
        ),
        "turn_artifact_stats": turn_artifact_stats(
            Path(run_root), str(provenance.get("backend") or "unknown")
        ),
    }
    atomic_write_json(destination, payload)
    return destination


def persist_turn_artifact(
    *,
    run_root: Path,
    backend: str,
    turn_index: int,
    message: str,
    raw: dict[str, Any],
    started_at: str,
    ended_at: str,
    duration_s: float,
) -> Path:
    """Persist one complete adapter turn in the durable results tree."""

    root = Path(run_root) / "trajectory" / backend
    root.mkdir(parents=True, exist_ok=True)
    # A resumed backend creates a fresh in-memory session object.  Its local
    # ``len(turns)`` therefore starts at one again; never let that overwrite a
    # turn from the pre-restart prefix.
    while (root / f"turn-{turn_index:06d}.json").exists():
        turn_index += 1
    payload = {
        "schema_version": TURN_OBSERVABILITY_SCHEMA_VERSION,
        "backend": backend,
        "turn_index": turn_index,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_s": duration_s,
        "request": {"message": message},
        "response": raw,
    }
    destination = root / f"turn-{turn_index:06d}.json"
    atomic_write_json(destination, payload)
    return destination
