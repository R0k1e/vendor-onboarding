"""Deterministic, idempotent ownership for runtime resources."""

from __future__ import annotations

from contextlib import ExitStack
from threading import Lock
from typing import Callable


class RuntimeLifecycle:
    """Own resources in startup order and release them in reverse order."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self._lock = Lock()
        self._closed = False

    def own(self, close: Callable[[], object]) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("runtime lifecycle is already closed")
            self._stack.callback(close)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._stack.close()

    def __enter__(self) -> "RuntimeLifecycle":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

