"""Shared process-tree cleanup helpers used by benchmark runners/backends."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import Any


_NOOP_NO_PSUTIL = False


def terminate_process_tree(
    process: int | subprocess.Popen[Any],
    *,
    timeout: float = 2.0,
    escalate: bool = True,
) -> None:
    """Terminate ``process`` and its descendants.

    Uses psutil when available. If psutil is missing, falls back to terminating
    only the immediate process id.
    """
    pid = _as_pid(process)
    if pid is None:
        return

    try:
        import psutil
    except Exception:
        _terminate_process_fallback(pid, timeout=timeout, escalate=escalate)
        return

    try:
        proc = psutil.Process(pid)
    except (TypeError, psutil.NoSuchProcess, psutil.AccessDenied):
        return

    children = []
    try:
        children = proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []

    for child in children:
        try:
            child.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        proc.terminate()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return

    _, alive = psutil.wait_procs(children + [proc], timeout=max(0.1, timeout))
    if not alive:
        return
    if not escalate:
        return

    for child in alive:
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def terminate_descendants_of_parent(
    parent_pid: int | None = None,
    *,
    timeout: float = 2.0,
) -> None:
    """Terminate all descendants of ``parent_pid`` (defaults to current pid)."""
    parent = parent_pid or os.getpid()
    try:
        import psutil
    except Exception:
        return
    try:
        proc = psutil.Process(parent)
        children = proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return
    for child in children:
        terminate_process_tree(child, timeout=timeout, escalate=True)


def _as_pid(process: int | subprocess.Popen[Any]) -> int | None:
    if isinstance(process, int):
        return int(process)
    return getattr(process, "pid", None)


def _terminate_process_fallback(
    pid: int,
    *,
    timeout: float = 2.0,
    escalate: bool = True,
) -> None:
    end_time = time.time() + timeout
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return

    try:
        while time.time() < end_time:
            os.kill(pid, 0)
            time.sleep(0.05)
    except OSError:
        return

    if not escalate:
        return

    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
