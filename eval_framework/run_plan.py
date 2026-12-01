"""Benchmark execution plans.

`BenchmarkRunPlan` is the contract between benchmark adapters and runtime
placements.  Keep these four axes independent when adding or modifying a
benchmark:

- `mode`: choose how the benchmark drives the agent.
  `run_once` means one prompt goes in and one final answer/result comes out.
  `run_session` means the benchmark host must stay in the loop and call the
  agent multiple times, inspect intermediate state, or provide turn feedback.

- `placement`: choose where the agent runtime is started.
  `local` runs the backend in this Python process. `harbor` runs through a
  Docker/container benchmark harness. Container placement must not imply a
  different run mode: a container benchmark can still be `run_once`.

- `files`: declare static task files copied into the agent workdir.
  Use this for PDFs, images, codebases, fixtures, and other task inputs. Do
  not hide file transfer in `metadata` or benchmark-specific bridge code.

- `initial_messages`: optional user messages committed with the run before
  live session delivery begins. Session backends may use this to seed the
  first input without making startup ordering part of the benchmark contract.

- `tool_profile`: declare the tool surface for this task.
  If the benchmark needs a live simulator, environment API, database, browser,
  or domain-specific tool, expose it here as MCP. If it needs backend-native
  modules, declare them here too; do not encode tools as placement-specific
  behavior or ad hoc backend hooks.

Other knobs (`args`, `limits`, `metadata`, backend kwargs) should remain
supporting details. If a new benchmark seems to need another top-level axis,
first check whether it is actually one of the four axes above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from eval_framework.backends.base import ToolProfile


RunMode = Literal["run_once", "run_session"]
RuntimePlacementName = Literal["local", "container", "harbor", "subprocess"]


@dataclass
class BenchmarkRunPlan:
    """Fully describes how one benchmark task should execute.

    Adapters build this object; runners and placements only interpret it. This
    keeps benchmark semantics out of the generic runner and avoids fallback
    paths such as benchmark-specific `run_task` methods.
    """

    mode: RunMode
    placement: RuntimePlacementName
    prompt: str
    model: str
    initial_messages: tuple[str, ...] = ()
    args: dict[str, Any] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    return_schema: Any | None = None
    tool_profile: ToolProfile | None = None
    limits: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
