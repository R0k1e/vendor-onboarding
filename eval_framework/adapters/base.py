"""Abstract base class for benchmark adapters.

Each adapter wraps one benchmark and exposes a uniform interface:
  - get_tasks()    → yield task dicts with at minimum an 'id' field
  - build_run_plan() → describe the independent execution axes for one task
  - evaluate_plan_response() → convert backend/placement output to a result
  - score_result() → extract a 0.0-1.0 scalar from the result dict

Adapters should express execution through BenchmarkRunPlan rather than adding
benchmark-specific runner branches. In particular, keep static files, runtime
placement, external MCP tools, and run_once/run_session mode orthogonal.
"""

from abc import ABC, abstractmethod
from typing import Any, Iterator

from eval_framework.backends.base import EvalResponse
from eval_framework.run_plan import BenchmarkRunPlan


class BenchmarkAdapter(ABC):
    """Interface that every benchmark adapter must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short benchmark identifier used in result filenames and logs."""

    @abstractmethod
    def get_tasks(self) -> Iterator[dict]:
        """Yield task dicts. Each dict must contain at least an 'id' field."""

    @abstractmethod
    def build_run_plan(
        self,
        task: dict,
        model: str,
        backend: str = "litellm",
        **kwargs: Any,
    ) -> BenchmarkRunPlan:
        """Describe how to execute a task across independent run axes."""

    @abstractmethod
    def evaluate_plan_response(
        self,
        task: dict,
        response: EvalResponse,
        model: str,
        backend: str = "litellm",
    ) -> dict:
        """Convert a placement response into the benchmark result dict."""

    @abstractmethod
    def score_result(self, task: dict, result: dict) -> float:
        """Return a scalar score in [0.0, 1.0] from a result dict."""

    def setup(self) -> None:
        """Optional: called once before tasks are run (e.g. start servers)."""

    def teardown(self) -> None:
        """Optional: called once after all tasks finish (e.g. stop servers)."""
