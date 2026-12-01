"""Shared primitives for backend-native context and token telemetry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from eval_framework.agent_session import (
    ContextCompactionEvent,
    TokenUsageSample,
)


class JsonlTail:
    """Incrementally read complete JSON objects from one or more JSONL files."""

    def __init__(self) -> None:
        self._offsets: dict[str, int] = {}
        self._remainders: dict[str, bytes] = {}

    def drain(self, paths: Iterable[Path]) -> list[tuple[Path, dict[str, Any]]]:
        rows: list[tuple[Path, dict[str, Any]]] = []
        for path in sorted({item.resolve() for item in paths if item.is_file()}):
            key = str(path)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            offset = self._offsets.get(key, 0)
            if size < offset:
                offset = 0
                self._remainders.pop(key, None)
            try:
                with path.open("rb") as stream:
                    stream.seek(offset)
                    chunk = stream.read()
                    self._offsets[key] = stream.tell()
            except OSError:
                continue
            data = self._remainders.pop(key, b"") + chunk
            if data and not data.endswith(b"\n"):
                complete, separator, remainder = data.rpartition(b"\n")
                if separator:
                    data = complete + separator
                    self._remainders[key] = remainder
                else:
                    self._remainders[key] = data
                    continue
            for line in data.splitlines():
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(value, dict):
                    rows.append((path, value))
        return rows


def stable_telemetry_id(
    source: str,
    session_id: str | None,
    native_order: int,
    value: object,
) -> str:
    encoded = json.dumps(
        [source, session_id, native_order, value],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def nonnegative_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def telemetry_record(
    item: ContextCompactionEvent | TokenUsageSample,
    *,
    simulated_day: int,
    slot: int,
    sequence_no: int,
    phase: str,
) -> dict[str, Any]:
    return {
        **asdict(item),
        "simulated_day": simulated_day,
        "slot": slot,
        "sequence_no": sequence_no,
        "phase": phase,
    }


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = tuple(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), default=str))
            stream.write("\n")


def dedupe_telemetry_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one persisted row per native observation.

    ``sample_id`` is the durable identity written by current backends.  The
    fallback keeps old hand-written/legacy rows safe during report rebuilds.
    This is intentionally done at the persistence boundary as well as in a
    backend: a process restart must not make an already observed native event
    payable a second time.
    """
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("source") or "").startswith("codex_session_jsonl:") and not any(
            row.get(field) is not None
            for field in (
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "cumulative_input_tokens",
                "cumulative_cached_input_tokens",
                "cumulative_output_tokens",
            )
        ):
            # Startup marker emitted before the first model response.
            continue
        if row.get("dedupe_key"):
            key = row["dedupe_key"]
        elif str(row.get("source") or "").startswith("codex_session_jsonl:") and any(
            row.get(field) is not None
            for field in (
                "cumulative_input_tokens",
                "cumulative_cached_input_tokens",
                "cumulative_output_tokens",
            )
        ):
            key = "|".join(
                str(row.get(field) or "")
                for field in (
                    "source",
                    "session_id",
                    "cumulative_input_tokens",
                    "cumulative_cached_input_tokens",
                    "cumulative_output_tokens",
                )
            )
        elif row.get("observed_at") is not None:
            # Prefer the native observation fingerprint over sample_id.  Old
            # versions included a process-local order in sample_id, so the
            # same event can have multiple legacy IDs after a resume.
            key = "|".join(
                str(row.get(field) or "")
                for field in (
                    "source",
                    "session_id",
                    "observed_at",
                    "input_tokens",
                    "cached_input_tokens",
                    "output_tokens",
                )
            )
        else:
            key = row.get("sample_id") or "|".join(
                str(row.get(field) or "")
                for field in ("source", "session_id", "sample_id")
            )
        key = str(key)
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result
