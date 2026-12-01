"""Domain-neutral onboarding mechanics shared by scenario packages."""

from eval_framework.benchmarks.onboarding.kernel.queueing import (
    QueueingKnobs,
    default_knobs,
)

__all__ = ("QueueingKnobs", "default_knobs")
