"""Prefix-stable homogeneous-Poisson pressure model.

The public difficulty surface has exactly three knobs: arrival intensity ``lambda``, normal
EFSM lifecycle budget ``W``, and continuation density ``d``.  Horizon and Agent output are not
inputs to any world draw.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class QueueingKnobs:
    """The complete external load surface: ``lambda``, ``W``, and ``d``."""

    arrival_rate: float = 7.0
    lifecycle_budget: int = 20
    density: float = 0.7

    def __post_init__(self) -> None:
        if not math.isfinite(self.arrival_rate) or self.arrival_rate < 0:
            raise ValueError("arrival_rate must be finite and non-negative")
        if self.lifecycle_budget < 2:
            raise ValueError("lifecycle_budget must be at least 2")
        if not math.isfinite(self.density) or not 0.0 <= self.density <= 1.0:
            raise ValueError("density must be in [0, 1]")


def default_knobs() -> QueueingKnobs:
    return QueueingKnobs()


def poisson_quantile(uniform: float, rate: float) -> int:
    """Inverse Poisson CDF with monotone coupling in ``rate`` for a shared uniform draw."""
    if not 0.0 <= uniform < 1.0:
        raise ValueError("uniform must be in [0, 1)")
    if rate < 0 or not math.isfinite(rate):
        raise ValueError("rate must be finite and non-negative")
    if rate == 0:
        return 0
    probability = math.exp(-rate)
    cumulative = probability
    value = 0
    while uniform >= cumulative:
        value += 1
        probability *= rate / value
        cumulative += probability
    return value


def daily_arrival_count(uniform: float, knobs: QueueingKnobs) -> int:
    """One homogeneous-Poisson draw, supplied by a day-stable world RNG."""
    return poisson_quantile(uniform, knobs.arrival_rate)


def total_arrival_volume(
    simulated_days: int,
    knobs: QueueingKnobs,
    *,
    uniforms: tuple[float, ...],
) -> int:
    """Total for an explicit prefix-stable sequence of daily uniform draws."""
    days = max(1, int(simulated_days))
    if len(uniforms) < days:
        raise ValueError("one stable arrival uniform is required per simulated day")
    return sum(daily_arrival_count(uniforms[day - 1], knobs) for day in range(1, days + 1))
