"""Local placement: run the session in this process."""

from __future__ import annotations

from typing import Any, Callable

from eval_framework.backends import get_backend
from eval_framework.backends.base import EvalRequest, EvalResponse
from eval_framework.run_plan import BenchmarkRunPlan


class LocalPlacement:
    def __init__(
        self,
        *,
        backend: str,
        backend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.backend = backend
        self.backend_kwargs = dict(backend_kwargs or {})

    def run_once(self, plan: BenchmarkRunPlan) -> EvalResponse:
        be = get_backend(self.backend, model=plan.model, **self.backend_kwargs)
        try:
            request = EvalRequest(
                prompt=plan.prompt,
                messages=plan.metadata.get("messages"),
                args=dict(plan.args),
                files=dict(plan.files),
                return_schema=plan.return_schema,
                metadata={
                    **dict(plan.metadata),
                    **({"tool_profile": plan.tool_profile} if plan.tool_profile else {}),
                },
                limits=plan.limits,
            )
            return be.run(request)
        finally:
            be.close()

    def run_session(
        self,
        plan: BenchmarkRunPlan,
        handler: Callable[[Any, Any, BenchmarkRunPlan], Any],
    ) -> Any:
        be = get_backend(self.backend, model=plan.model, **self.backend_kwargs)
        try:
            return be.run_session(lambda runner, hub: handler(runner, hub, plan))
        finally:
            be.close()

