from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EnvironmentLease:
    """Task-scoped benchmark environment lease."""

    base_url: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
