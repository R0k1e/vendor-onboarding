"""Backend-neutral runtime contract used by all four baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from eval_framework.agent_session import (
    AgentDelivery,
    AgentSlotResult,
    AgentTelemetryBatch,
)


@dataclass(frozen=True)
class RuntimeRequest:
    backend: str
    model: str
    run_root: Path
    source_workspace: Path
    visible_files: tuple[str, ...]
    mailbox: Mapping[str, str]
    provider: Mapping[str, str]
    timeout_s: float
    trace: bool = True


@dataclass(frozen=True)
class RuntimeCapabilities:
    workspace_read: bool
    workspace_write: bool
    skill_read: bool
    file_search: bool
    command_execution: bool
    mailbox_list: bool
    mailbox_read: bool
    mailbox_send: bool
    provider_ready: bool
    trace_writable: bool
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        required = (
            self.workspace_read,
            self.workspace_write,
            self.skill_read,
            self.file_search,
            self.command_execution,
            self.mailbox_list,
            self.mailbox_read,
            self.mailbox_send,
            self.provider_ready,
            self.trace_writable,
        )
        return all(required)


@dataclass(frozen=True)
class RuntimeContext:
    request: RuntimeRequest
    workspace: Path
    backend_home: Path
    transport_root: Path
    trace_path: Path
    environment: Mapping[str, str]
    capabilities: RuntimeCapabilities | None = None


@dataclass(frozen=True)
class RuntimeSummary:
    backend: str
    status: str
    reason: str
    trace_path: Path | None
    native: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class BaselineRuntime(Protocol):
    """The only lifecycle surface the benchmark driver may consume."""

    def provision(self, request: RuntimeRequest) -> RuntimeContext: ...

    def start(self, context: RuntimeContext) -> None: ...

    def check_ready(self) -> RuntimeCapabilities: ...

    def deliver(self, deliveries: tuple[AgentDelivery, ...]) -> AgentSlotResult: ...

    def drain_telemetry(self) -> AgentTelemetryBatch: ...

    def close(self, reason: str = "completed") -> RuntimeSummary: ...

