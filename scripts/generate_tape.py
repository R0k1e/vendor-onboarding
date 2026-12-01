#!/usr/bin/env python3
"""Generate a Vendor Onboarding event tape (no model, no API key).

A tape is the complete typed event stream that the simulator delivers to an
agent: one JSON object per event, ordered by ``sequence_no``. The tape is a
pure function of the seed, the horizon (days) and the three queueing knobs, so
the same arguments always produce the same file.

The paper's three 14-day tapes use the production knobs (lambda 7, W 20, d 0.7):

    uv run python scripts/generate_tape.py --seed 9828 --out tapes/seed-9828.jsonl
    uv run python scripts/generate_tape.py --seed 1007 --out tapes/seed-1007.jsonl
    uv run python scripts/generate_tape.py --seed 4242 --out tapes/seed-4242.jsonl

New tapes vary the seed, horizon and knobs:

    uv run python scripts/generate_tape.py --seed 1 --days 28 \\
        --arrival-rate 10 --lifecycle-budget 15 --density 0.5 --out tapes/custom.jsonl

Each row carries sequence_no, event_id, day, slot, event_class,
obligation_id and payload, with keys sorted (the format of the paper's data
release). ``--summary`` prints event counts per day and class instead of
writing the tape.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import hashlib
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_framework.benchmarks.onboarding.kernel import queueing  # noqa: E402
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (  # noqa: E402
    generate_world,
)

PAPER_SEEDS = (9828, 1007, 4242)


def _plain(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    return value


def tape_rows(
    seed: int,
    days: int = 14,
    *,
    arrival_rate: float | None = None,
    lifecycle_budget: int | None = None,
    density: float | None = None,
    initial_open: int = 0,
) -> list[dict]:
    knobs = queueing.default_knobs()
    overrides = {
        name: value
        for name, value in (
            ("arrival_rate", arrival_rate),
            ("lifecycle_budget", lifecycle_budget),
            ("density", density),
        )
        if value is not None
    }
    if overrides:
        knobs = replace(knobs, **overrides)
    world = generate_world(seed, days, knobs, initial_open=initial_open)
    return [
        {
            "sequence_no": event.sequence_no,
            "event_id": event.event_id,
            "day": event.time.day,
            "slot": event.time.slot,
            "event_class": _plain(event.event_class),
            "obligation_id": event.obligation_id,
            "payload": _plain(event.payload),
        }
        for event in world.event_stream
    ]


def render(rows: list[dict]) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--days", type=int, default=14, help="business days (default: 14)")
    parser.add_argument("--arrival-rate", type=float, default=None,
                        help="lambda: mean new obligations per day (default: 7)")
    parser.add_argument("--lifecycle-budget", type=int, default=None,
                        help="W: obligation lifespan in days, >= 2 (default: 20)")
    parser.add_argument("--density", type=float, default=None,
                        help="d: continuation density in [0, 1] (default: 0.7)")
    parser.add_argument("--initial-open", type=int, default=0,
                        help="obligations already open at day 1 (default: 0)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, default=None,
                        help="write the tape here (default: stdout)")
    output.add_argument("--summary", action="store_true",
                        help="print counts per day and event class instead of the tape")
    args = parser.parse_args(argv)

    rows = tape_rows(
        args.seed,
        args.days,
        arrival_rate=args.arrival_rate,
        lifecycle_budget=args.lifecycle_budget,
        density=args.density,
        initial_open=args.initial_open,
    )
    if args.summary:
        knobs = queueing.default_knobs()
        print(
            f"seed={args.seed} days={args.days} "
            f"lambda={args.arrival_rate if args.arrival_rate is not None else knobs.arrival_rate} "
            f"W={args.lifecycle_budget if args.lifecycle_budget is not None else knobs.lifecycle_budget} "
            f"d={args.density if args.density is not None else knobs.density} "
            f"events={len(rows)} obligations={len({r['obligation_id'] for r in rows if r['obligation_id']})}"
        )
        by_class = Counter(row["event_class"] for row in rows)
        for name, count in sorted(by_class.items()):
            print(f"  {name:<24} {count}")
        return 0
    text = render(rows)
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        print(f"{args.out}: {len(rows)} events, sha256 {digest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
