"""Runtime placement interfaces for benchmark execution.

Placements decide where the runtime starts, not what the benchmark means.
They consume `BenchmarkRunPlan` and must preserve the plan's independent axes:
files stay as file injection, MCP tools stay as `tool_profile`, and run mode
stays as either `run_once` or `run_session`.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

from eval_framework.backends.base import EvalResponse
from eval_framework.run_plan import BenchmarkRunPlan


class RuntimePlacement(Protocol):
    def run_once(self, plan: BenchmarkRunPlan) -> EvalResponse:
        """Run a single benchmark plan to completion."""

    def run_session(
        self,
        plan: BenchmarkRunPlan,
        handler: Callable[[Any, Any, BenchmarkRunPlan], Any],
    ) -> Any:
        """Run a host-driven benchmark session."""
