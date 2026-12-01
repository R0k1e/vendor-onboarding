"""Backend-neutral JSONL trace records."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Mapping


@dataclass(frozen=True)
class TraceRecord:
    backend: str
    session_id: str
    turn_id: str
    type: str
    status: str
    event_id: str | None = None
    tool: str | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    detail: Mapping[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class NormalizedTraceWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def append(self, record: TraceRecord) -> None:
        payload = json.dumps(asdict(record), sort_keys=True, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(payload + "\n")

