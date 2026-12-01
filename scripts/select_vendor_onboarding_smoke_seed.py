#!/usr/bin/env python
"""Select a production-knob seven-day smoke seed without using an API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    find_smoke_seed,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--last-seed", type=int, default=10_000)
    parser.add_argument("--min-causal-events", type=int, default=3)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--seed-only", action="store_true")
    args = parser.parse_args()
    seed, summary = find_smoke_seed(
        simulated_days=args.days,
        first_seed=args.first_seed,
        last_seed=args.last_seed,
        min_causal_events=args.min_causal_events,
    )
    report = {
        "seed": seed,
        "simulated_days": args.days,
        "min_causal_events": args.min_causal_events,
        "fixture": summary,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    if args.seed_only:
        print(seed)
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
