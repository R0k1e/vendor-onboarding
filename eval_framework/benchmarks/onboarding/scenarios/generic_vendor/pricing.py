"""Model-specific USD rates per million tokens.

Set VENDOR_ONBOARDING_PRICING to a JSON object keyed by model ID to supply
input, cached_input (optional), and output rates for a run.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace

PRICING_ENV_VAR = "VENDOR_ONBOARDING_PRICING"


@dataclass(frozen=True)
class ModelPricing:
    """One rate card, in USD per million tokens."""

    label: str
    input: float
    cached_input: float
    output: float
    model: str = ""

    @property
    def basis(self) -> str:
        return (
            f"{self.label}: uncached input ${self.input:g}/M, "
            f"cached input ${self.cached_input:g}/M, output ${self.output:g}/M"
        )

    def estimate(
        self,
        *,
        uncached_input_tokens: float,
        cached_input_tokens: float,
        output_tokens: float,
    ) -> float:
        return (
            (uncached_input_tokens or 0) / 1_000_000 * self.input
            + (cached_input_tokens or 0) / 1_000_000 * self.cached_input
            + (output_tokens or 0) / 1_000_000 * self.output
        )


MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-5.4": ModelPricing(
        label="GPT-5.4 Standard short context",
        input=2.50,
        cached_input=0.25,
        output=15.0,
    ),
    # OpenAI API pricing (2026-10-09), standard short-context rate.
    "gpt-5.6-terra": ModelPricing(
        label="GPT-5.6 Terra Standard short context",
        input=2.00,
        cached_input=0.20,
        output=12.0,
    ),
}


def _env_overrides() -> dict[str, ModelPricing]:
    raw = os.environ.get(PRICING_ENV_VAR)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{PRICING_ENV_VAR} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{PRICING_ENV_VAR} must be a JSON object of model -> rates")
    overrides: dict[str, ModelPricing] = {}
    for model, rates in parsed.items():
        if not isinstance(rates, dict):
            raise ValueError(f"{PRICING_ENV_VAR}[{model!r}] must be an object")
        try:
            overrides[model] = ModelPricing(
                label=str(rates.get("label") or model),
                input=float(rates["input"]),
                cached_input=float(
                    rates["cached_input"] if "cached_input" in rates else rates["input"]
                ),
                output=float(rates["output"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{PRICING_ENV_VAR}[{model!r}] needs numeric 'input' and 'output' "
                f"(and optionally 'cached_input'): {exc}"
            ) from exc
    return overrides


def resolve_pricing(model: str | None) -> ModelPricing | None:
    """Return the exact model's rate card, when available."""
    name = (model or "").strip()
    card = {**MODEL_PRICING, **_env_overrides()}.get(name)
    return replace(card, model=name) if card is not None else None
