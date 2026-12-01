"""Backend factory and public API."""

from eval_framework.backends.base import (
    BaseBackend,
    CompletionResult,
    EvalRequest,
    EvalResponse,
    MailboxDelivery,
)
from eval_framework.backends.claude_code_backend import ClaudeCodeBackend
from eval_framework.backends.codex_backend import CodexBackend
from eval_framework.backends.hermes_backend import HermesBackend
from eval_framework.backends.openclaw_backend import OpenClawBackend


BACKENDS: dict[str, type[BaseBackend]] = {
    "claude": ClaudeCodeBackend,
    "codex": CodexBackend,
    "hermes": HermesBackend,
    "openclaw": OpenClawBackend,
}
"""Every backend name this framework accepts, and the class behind it."""


def get_backend(name: str, model: str, **kwargs) -> BaseBackend:
    """Instantiate a backend by name.

    Args:
        name: A key of ``BACKENDS``.
        model: Model identifier forwarded to the backend.
        **kwargs: Backend-specific constructor arguments.
    """
    if name not in BACKENDS:
        raise ValueError(f"Unknown backend: {name!r}. Choose from: {list(BACKENDS)}")
    return BACKENDS[name](model=model, **kwargs)


def mailbox_delivery_for(name: str) -> MailboxDelivery:
    """How the named backend takes a benchmark mailbox.

    Answered from the name, because a benchmark decides how to hand over a
    mailbox while building its run plan -- before any backend is constructed.
    Reading the backend's own declaration keeps that decision out of the
    benchmark, which would otherwise have to keep its own list of which
    backends want environment and which want a file.

    A name this factory does not build still gets an answer. Benchmarks run
    synthetic strategies under names of their own (`oracle`, `empty`, and the
    rest), and those never open a mailbox; refusing them here would fail a run
    plan over a question that never gets asked. The answer is the default, so
    an unrecognized name behaves exactly as it did before this existed.
    Constructing a backend is where an unknown name is an error -- see
    `get_backend`.
    """

    backend = BACKENDS.get(name)
    if backend is None:
        return BaseBackend.mailbox_delivery
    return backend.mailbox_delivery


__all__ = [
    "BACKENDS",
    "BaseBackend",
    "CompletionResult",
    "EvalRequest",
    "EvalResponse",
    "MailboxDelivery",
    "mailbox_delivery_for",
    "ClaudeCodeBackend",
    "CodexBackend",
    "HermesBackend",
    "OpenClawBackend",
    "get_backend",
]
