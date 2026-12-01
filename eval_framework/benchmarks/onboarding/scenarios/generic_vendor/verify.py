"""Stable module entrypoint for the zero-API verification suite."""

from scripts.vendor_onboarding_verify import (
    REFERENCE_DAYS,
    REFERENCE_SEEDS,
    GateResult,
    g3_pressure_measurability,
    main,
    run_all_gates,
)

__all__ = (
    "REFERENCE_DAYS",
    "REFERENCE_SEEDS",
    "GateResult",
    "g3_pressure_measurability",
    "run_all_gates",
)


if __name__ == "__main__":
    raise SystemExit(main())
