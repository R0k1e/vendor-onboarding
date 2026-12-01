"""Declarative differences beneath the common baseline runtime contract."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class NativeDriverKind(StrEnum):
    PROCESS = "process"
    GATEWAY = "gateway"


@dataclass(frozen=True)
class BaselineRuntimeSpec:
    name: str
    driver: NativeDriverKind
    requires_filesystem_mail_socket: bool = False
    has_native_inbound_channel: bool = False


BASELINE_RUNTIME_SPECS = {
    "codex": BaselineRuntimeSpec("codex", NativeDriverKind.PROCESS),
    "claude": BaselineRuntimeSpec(
        "claude",
        NativeDriverKind.PROCESS,
        requires_filesystem_mail_socket=True,
    ),
    "openclaw": BaselineRuntimeSpec("openclaw", NativeDriverKind.GATEWAY),
    "hermes": BaselineRuntimeSpec(
        "hermes",
        NativeDriverKind.GATEWAY,
        has_native_inbound_channel=True,
    ),
}

