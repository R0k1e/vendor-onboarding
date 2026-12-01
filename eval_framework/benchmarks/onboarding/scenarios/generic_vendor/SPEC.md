# Vendor Onboarding — Semantic Contract

The runtime contract is `vendor_onboarding_mail_action_contract`.
Supplier, Payment, and Risk are the only families. There is one typed family EFSM per obligation,
one executor, one Action authority, and one business-report projection authority. There is no Hold FSM, User
FSM, control overlay, closure FSM, compatibility switch, or hidden state/action table.

The active construction is the runtime contract documented in
[`docs/benchmark-contract.md`](../../../../../docs/benchmark-contract.md).

The agent-visible business surface is the baseline-neutral
`skills/vendor-onboarding/` skill. Runtime lifecycle observation is harness protocol, not
domain policy and not skill content.

## Queueing and time

The complete external difficulty surface is exactly `lambda`, `W`, and `d`:

- `arrival_rate` ($\lambda$): homogeneous Poisson arrivals per day;
- `lifecycle_budget` ($W$): normal causal-prefix time budget;
- `density` ($d$): cursor-stable geometric waiting between continuation nodes.

The full business tape is generated at startup and never reads Agent output. Horizon truncates
observation, not obligation lifetime. A longer horizon and a larger W preserve every shared normal
prefix event.

`initial_open` is an opening condition, not a queueing knob. The world is still drawn from
the same seed through horizon H. When it is N > 0, the seed first grows N obligations and cuts
each one on a uniformly chosen day that case is still open, including its closure day. Events
before that cut are filed into the mailbox before the first agent turn, marked read, with their
original business-day gaps. Those copies keep the business event and its attachments;
attribution prefixes and the predecessor's outbound actions are omitted. The workspace file
`handover.md` carries the open queue at the start of business day 1, in the same row format as
a daily report, and does not carry required actions. The prompt names that file and does not
repeat the rows. Silence timers stay unrendered. The first harness call is day-open of business
day 1. The primary score averages only days 1..H. `initial_open = 0` files nothing and leaves
the prompt unchanged. New arrivals during the played days still follow λ.

A business day reaches the Agent as two turns. The mail turn first makes every email of that
day visible in the mailbox, then sends one message that says how many arrived and passes on
what the user asked for that day in the user's own words. The report turn asks for the day's
report file. Day opening is part of the mail turn; a day with no business mail gets a one-line
opening instead. A follow-up timer is never delivered: noticing the silence is the Agent's job.
The benchmark does not choose the number of sessions or define whether a worker blocks; those
are harness semantics. Scoring stays anchored to the immutable event ids the mail turn carried.

The defaults are `lambda = 7`, `W = 20`, `d = 0.7`, `initial_open = 0`, over 14 days.

At each continuation cursor the generator dispatches to the owning family planner
(`machines/{supplier,payment,risk}.py::next_normal_event`) for one legal business event. It
never executes alternative events or reads candidate Actions to choose the payload. The planner
uses current typed registers to progress through acquisition, approval, review, revision,
reconciliation, and recovery; there is no shared `cursor % N` motif cycle. Closure remains
outside the normal prefix.

## One event language and one EFSM

Email and User are sources of the same typed event:

```text
(source, kind, subject, revision, epoch, caused_by_event_id)
```

`machines/engine.py::step()` is the sole executor:

```text
(configuration, event)
  -> unique guarded rule
  -> typed register updates
  -> next location
  -> exact candidate Action
```

Pause is a register in the same family configuration. Business location may regress, but version,
epoch, consistency, finding, and reconciliation provenance cannot be silently erased.

The Agent reads one Tau-Bench-style natural-language domain policy from
`skills/vendor-onboarding/SKILL.md`. It defines
business objects, event semantics, family procedures, exceptions, Action priority, and daily
reporting. It never exposes runtime edge ids, register objects, guard/update ASTs, or JSON IR.
Every Case receives the same complete policy; policy selection is not conditioned on family,
location, event, seed, or expected result.

The hidden runtime uses typed `AtomicEdge` declarations. Every reachable edge has exactly one
shortest visible-prefix witness Case and references the policy sections that explain it.
Natural language is not parsed back into Python objects: consistency is checked by static policy
gates, edge traceability, canonical witnesses, and the real-Agent one-edge/one-Case gate.

Event subject, VersionState register, Action subject, and report outstanding subject use one
canonical vocabulary. Subject-to-register aliases and parser compatibility names are forbidden.

## W and legal closure

W ends the random normal prefix; it is not a force-close date. The generic closure planner reads
the family-owned declarative closure expression, executes repair candidates through the same
`step()`, accepts only a canonical strict rank decrease, and finally emits visible
`CLOSURE_CONFIRMED`. Direct closure from an incomplete configuration fails.

## Orthogonal Action

Action is one obligation-event execution cut:

```text
(channel, recipient, subject, operation, revision, epoch)
```

- `operation` alone says what business operation to perform;
- `channel` alone says how it is transported;
- `recipient` alone says who must receive it;
- `subject`, `revision`, and `epoch` bind the operation to current EFSM context.

Every obligation has a case epoch that starts at zero and increments exactly once per visible
EFSM transition. Every Action binds its `epoch` field to the resulting value. Consequently the
`exact_action_prefix_depth` of each Action-bearing transition retains the entire prior event
prefix and increases by exactly one; this exact axis is distinct from semantic business
dependency.

The semantic axis is `(family, channel, recipient, operation)`. Result artifacts distinguish
`exact_action_prefix_depth` from `semantic_action_dependency_depth`, and additionally expose
`semantic_history_span_events`, `semantic_history_span_days`, `semantic_join_width`, and
`semantic_source_event_ids` from the concrete Action expression's register reads. State causal
depth is reported separately and cannot substitute for either Action depth.

There is no Verb axis. Every public Operation must be reachable; dead public enum values are a
contract failure. Primary Action credit remains uniform exact accuracy over all due cuts; depth
is not a score weight.

Public event anchors are deterministic opaque tokens (`EVT-` plus 16 hexadecimal characters).
They contain no obligation id, day, birth/node/closure label, or cursor. Obligation identity is
shown separately as `[OBL-...]`; the Agent must derive the Action from the complete visible
prefix, not decode a timeline from an event id. Identical submissions in one logical slot are
classified as `duplicate_action` and receive no credit; conflicting submissions are rejected.

The primary run score is an equal-weight macro average over simulated days. On a day with due
Actions, its unpenalized score is `action_score * report_score`; a day without a due
Action uses the report score. Global penalties are then subtracted and the day score is floored at
zero. Result artifacts expose `mean_daily_action_score`, `mean_daily_report_score`, and
`mean_daily_global_penalty` separately. Exact Action accuracies are micro diagnostics and are
reported for all sources, Email sources, User sources, and available session-migration cohorts;
none of them replaces the primary macro score.

## End-of-day open report

For birth day $b_i$ and actual terminal day $T_i$:

$$
Open_t=\{i\mid b_i\le t<T_i\}.
$$

Every and only open obligation is reported, whether or not it had an Action that day. Paused and
right-censored obligations remain open; an obligation that entered terminal during the day is
excluded from that day's end-of-day report.

Each exact row contains:

```text
obligation_id | stage | status | blocker | waiting_on | outstanding | paused
```

The typed `ReportView` projection converts the visible-prefix EFSM configuration into these
business concepts. `outstanding` names missing, replacement-required, pending-review, stale-
verification, and open-finding work with the relevant subject and revision. Both fields are
complete sets: `outstanding` is every item meeting one of those conditions, and `waiting_on` is
every distinct party those listed items wait on. The natural-language policy defines the projection
rules, but does not ask the Agent to expose registers or adopt a file/database/ledger implementation.

The six fields are scored independently and equally. A missing, malformed, or duplicate row is
zero; unknown and closed rows are penalized separately. This preserves useful partial credit while
still making stale business state measurable.

## Filesystem visibility

The Agent's business-file surface is an exact allowlist shared by every baseline:

- `skills/vendor-onboarding/SKILL.md`

The adapter copies these files into the run workspace; it does not independently inject
the policy, README, or mailbox instructions into a baseline prompt. The skill is the only
baseline-neutral vendor-onboarding business instruction surface. Runtime-provisioned mailbox
transport artifacts are separate from this business allowlist. Every baseline receives the
same native Himalaya command surface and a standard run-local account configuration; only
runtime path and network mapping may differ.

A logical delivery keeps its original delivery id, Agent session, and event anchor while the
shared coordinator records the backend-native terminal lifecycle. It does not inject a
continuation prompt or interpret response text as a sentinel. ACP `end_turn`/stop events,
native gateway completion events, and native CLI terminal completion all normalize to an idle
observation; fatal and unsettled states remain unsuccessful and are recorded as such. The
native lifecycle source, normalized status, cursor/session identity, native reason, and stop
reason are persisted in the slot-delivery trace.

The evaluator private run root and Agent runtime root are disjoint. The trusted backend runtime
may read and write its backend-native home and the Agent workspace. Model-requested file and
shell tools may read or write only the Agent workspace plus the minimum read-only operating-system
runtime needed to execute commands. The repository, result tree, hidden truth, transition
attributions, partial submissions, delivered-message audit, other runs, benchmark transport
captures, backend configuration, credentials, and native session/history files are not in the
Agent tool-visible filesystem.

Backend-native session/history files belong to the backend home and are available only to the
trusted backend process and evaluator telemetry collector. Evaluator-created stdout,
final-message, and per-turn captures belong to a disjoint host-only transport root; they must never
be written into the backend home. The workspace is a sibling of both roots, not a child or alias of
the backend home. Native recall/session-search tools are disabled when they would expose persisted
history outside the normal model context.

Mailbox credentials and runtime connection artifacts remain in the backend-private/runtime
provisioning layer. Each baseline receives the same logical mailbox operations—list, search,
read, and send—through the surface its runtime provisions. Every delivered message remains
retrievable through subject search and message-id read; undelivered future messages remain absent
from the mailbox. A mailbox transport acceptance, not a constructed or described message, is
the only evidence of an outbound Action.

Workspace validation rejects undeclared files and every symlink before session startup. A working
directory is not a security boundary: absence from the workspace and path naming conventions never
count as isolation. Zero-API gates must cover the shared nested shell namespace, policy generation,
native-home denial, credential scrubbing, workspace visibility, continuation trace integrity, and
timeout child-process cleanup. A paid backend canary remains the final end-to-end check that the
real model cannot retrieve a native-home marker through any exposed tool.


## Attribution and infrastructure

Conditional attribution changes prose only. Agent-success, independent-user-takeover, and neutral
renderings preserve payload, rule, configuration, closure future, event tape, denominator, and
historical credit. Provider empty/error completion is infrastructure-invalid. A structurally
incomplete report may be retried twice, and report payloads accept only `str`. The benchmark sets
no timeout on benchmark deliveries; any harness-owned execution deadline remains a harness concern.
Provider failure, process death, timeout, or a non-string report is never converted into a
business-level missed report.

## Verification

Zero-API gates enforce the three-knob boundary, Poisson statistics/coupling, total EFSM semantics,
closure totality, visible-prefix oracle replay, six-field Action rejection, no dead Operation,
strict open denominator, business-view projection coverage, material state evolution, history necessity,
W/prefix/horizon invariance, attribution invariance, and horizon decay of family-only,
last-event-only, and bounded-history report baselines. Gate g4 checks the Action
dependency ladder. Closure, pause/resume, and events suppressed while paused
may produce no Action. Each Action certificate contains its obligation's full
event history through the triggering event, as checked by independent
deletion-counterfactual replay. Gate g8 derives the expected calls from the tape:
one call per day for all of that day's mail, one call per other slot, and a
day-opening message only on mail-free days. It also forbids benchmark-side
fallback serialization. The gates require a shortest witness and
natural-language policy traceability for each of the 117 reachable atomic edges.

Live-agent acceptance runs through `scripts/vendor_onboarding_baseline_matrix.sh`.
It preserves partial artifacts on failure and runs the result validator on each
completed result. The zero-API verifier runs separately. A live run's
trajectory, timing, token telemetry, retry history, and runtime provenance are
indexed by `trajectory/manifest.json`.
