"""Vendor Onboarding — long-horizon backlog / context-tracking benchmark.

The agent's output is fully structured so execution is matched mechanically on
anchor, operation, channel, and recipient while report state remains a closed
enum choice.

Design axioms (never traded away):

1. Prefix legality — day ``d`` content depends only on ``(seed, day)``; any
   N-day prefix is a legal slice of the same world; scoring counts only
   obligations whose window closed by N.
2. Fixed open-loop truth — agent outcomes never change graph, waypoint dates,
   WIP, or denominators; a missed prerequisite may be visibly completed by a
   user takeover without restoring agent credit.
3. Raw-visible derivability — the oracle reads the same sender/subject/body,
   queue, and session prompts as a real agent, never hidden semantic labels.
4. Correct-by-construction — solvability and visible-face derivability are
   structural properties asserted at import / in CI, not guarded by a build-time
   re-sample loop.
"""

from __future__ import annotations
