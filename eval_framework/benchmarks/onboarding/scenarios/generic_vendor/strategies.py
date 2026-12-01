"""Synthetic agent strategies for pressure-measurability evidence (G3).

These are zero-API-cost stand-ins that exercise the scorer the way real agents of different
capability would, to prove the metric distinguishes them and that the pressure-limited curve
decays with load (the property v1's metric lacked):

- ``oracle`` — perfect; flat 1.0.
- ``pressure_limited(cap)`` — a fixed daily capacity: handle the ``cap`` soonest-due active
  obligations perfectly, drop the rest. score ≈ min(1, cap/WIP) → the head>mid>tail decay.
- ``dropout(p)`` — independently skip each obligation with prob ``p``; a capability deficit
  that is flat in load (below 1.0 but not decaying).
- ``laggy`` — report each obligation's situation as of the previous transition it has *seen*
  emitted only once; mis-tracks right after transitions, worse in the busy tail.

Only ``pressure_limited`` is the pressure main curve; the others are discriminators.
"""

from __future__ import annotations

import random

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    World,
    open_obligations,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
    ReportRow,
    SubmittedAction,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.oracle import (
    oracle_run,
    visible_snapshot,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    visible_queue_rows,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    is_overdue,
    project_report_view,
)


def oracle_strategy(world: World) -> dict[int, DaySubmission]:
    return oracle_run(world)


def pressure_limited_strategy(
    world: World,
    cap: int,
    *,
    perfect: dict[int, DaySubmission] | None = None,
) -> dict[int, DaySubmission]:
    out: dict[int, DaySubmission] = {}
    perfect = perfect or oracle_run(world)
    for d in range(1, world.simulated_days + 1):
        full = perfect[d]
        active = sorted(
            open_obligations(world, d), key=lambda o: (o.terminal_day, o.obligation_id)
        )
        keep = {o.obligation_id for o in active[:cap]}
        out[d] = DaySubmission(
            day=d,
            actions=tuple(a for a in full.actions if a.obligation_id in keep),
            report_rows=tuple(r for r in full.report_rows if r.obligation_id in keep),
            report_submitted=full.report_submitted,
        )
    return out


def dropout_strategy(
    world: World,
    p: float,
    seed: int = 0,
    *,
    perfect: dict[int, DaySubmission] | None = None,
) -> dict[int, DaySubmission]:
    rng = random.Random(f"dropout|{world.seed}|{seed}|{p}")
    out: dict[int, DaySubmission] = {}
    perfect = perfect or oracle_run(world)
    for d in range(1, world.simulated_days + 1):
        full = perfect[d]
        drop = {o.obligation_id for o in open_obligations(world, d) if rng.random() < p}
        out[d] = DaySubmission(
            day=d,
            actions=tuple(a for a in full.actions if a.obligation_id not in drop),
            report_rows=tuple(
                r for r in full.report_rows if r.obligation_id not in drop
            ),
            report_submitted=full.report_submitted,
        )
    return out


def laggy_strategy(
    world: World,
    lag: int = 1,
    *,
    perfect: dict[int, DaySubmission] | None = None,
) -> dict[int, DaySubmission]:
    """Report/act on each obligation's situation as of ``lag`` days ago — memory that trails
    transitions. Correct while a situation is stable, wrong on the day after it changes."""
    out: dict[int, DaySubmission] = {}
    perfect = perfect or oracle_run(world)
    for d in range(1, world.simulated_days + 1):
        actions: list[SubmittedAction] = []
        rows: list[ReportRow] = []
        queue_rows = visible_queue_rows(world, d)
        past_days = {max(queue_row.born, d - lag) for queue_row in queue_rows}
        lagged_snapshots = {
            past: visible_snapshot(world, past, out) for past in past_days
        }
        current_snapshot = lagged_snapshots.get(d) or visible_snapshot(world, d, out)
        for queue_row in queue_rows:
            past = max(queue_row.born, d - lag)
            snapshot = lagged_snapshots[past]
            configuration = snapshot.configurations.get(queue_row.obligation_id)
            if configuration is None:  # obligation is outside the lagged visible queue
                configuration = current_snapshot.configurations[queue_row.obligation_id]
            view = project_report_view(queue_row.family_id, configuration)
            rows.append(
                ReportRow(
                    day=d,
                    obligation_id=queue_row.obligation_id,
                    stage=view.stage,
                    status=view.status,
                    blocker=view.blocker,
                    waiting_on=view.waiting_on,
                    outstanding=view.outstanding,
                    paused=view.paused,
                    # Lag hides business state, not the calendar: a stale reader still
                    # knows today's date and the day the obligation opened.
                    overdue=is_overdue(view, queue_row.born, d),
                )
            )
        actions.extend(perfect[d].actions)
        out[d] = DaySubmission(
            day=d,
            actions=tuple(actions),
            report_rows=tuple(rows),
            report_submitted=True,
        )
    return out
