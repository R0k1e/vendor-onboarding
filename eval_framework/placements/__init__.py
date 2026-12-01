"""Runtime placement factory."""

from __future__ import annotations

from typing import Any

from eval_framework.placements.local import LocalPlacement
from eval_framework.run_plan import BenchmarkRunPlan


def get_placement(
    plan: BenchmarkRunPlan,
    *,
    backend: str,
    backend_kwargs: dict[str, Any] | None = None,
):
    if plan.placement == "local":
        return LocalPlacement(backend=backend, backend_kwargs=backend_kwargs)
    raise ValueError(f"Unknown runtime placement: {plan.placement!r}")


__all__ = ["LocalPlacement", "get_placement"]
