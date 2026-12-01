"""One failure taxonomy shared by every baseline runtime."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RuntimeFailureKind(StrEnum):
    CONFIGURATION_INVALID = "configuration_invalid"
    CAPABILITY_MISSING = "capability_missing"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    BACKEND_STARTUP_FAILED = "backend_startup_failed"
    BACKEND_TURN_TIMEOUT = "backend_turn_timeout"
    MAILBOX_UNAVAILABLE = "mailbox_unavailable"
    TOOL_FAILED = "tool_failed"
    AGENT_TASK_FAILED = "agent_task_failed"


@dataclass(frozen=True)
class RuntimeFailure:
    kind: RuntimeFailureKind
    message: str
    fatal: bool
    backend_detail: str | None = None

