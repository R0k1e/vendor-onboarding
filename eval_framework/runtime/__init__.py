"""Shared runtime contract for every vendor-onboarding baseline."""

from .protocol import (
    BaselineRuntime,
    RuntimeCapabilities,
    RuntimeContext,
    RuntimeRequest,
    RuntimeSummary,
)

__all__ = [
    "BaselineRuntime",
    "RuntimeCapabilities",
    "RuntimeContext",
    "RuntimeRequest",
    "RuntimeSummary",
]

