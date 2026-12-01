# Vendor Onboarding benchmark contract

Vendor Onboarding is a long-horizon mailbox benchmark over one typed event
stream and three obligation families: supplier onboarding, payment cleanup,
and risk audit.

Every baseline receives the same:

- business workspace and file hashes;
- `skills/vendor-onboarding/SKILL.md` plus its references;
- mailbox list/read/send contract;
- event-delivery order and report cutoffs;
- model and inference route;
- timeout and failure taxonomy;
- result and normalized-trace schema.

The active machine-readable contract identifier is
`vendor_onboarding_mail_action_contract`. It identifies the schema; it is
not a benchmark product version and is not exposed as a separate benchmark
name.

The four runtime adapters differ only below the shared `BaselineRuntime`
boundary:

- Codex and Claude Code use process drivers;
- OpenClaw and Hermes use resident gateway drivers.

Workspace, skill, mailbox, readiness, lifecycle, failures, and trace are owned
by `eval_framework/runtime/`, not by individual backend adapters.

## Run export contract

Every live run exports a self-describing artifact package below its run root.
`result.json` is the scored business record; `run_timing.json` contains active
turn time and wall-clock time; `provider_health.json` records one harness
disposition per delivered turn; and `report_attempts.json` records report
retries, rejected lines, and the selected attempt.

`trajectory/manifest.json` is the index for the package. Its `provenance`
object is copied into `result.json` and `telemetry/daily_summary.json` and
contains the backend, model, requested harness version, locked and observed
source revisions, CLI versions, route, wire protocol, evaluator revision, and
runtime versions. Gateway URLs are exported without credentials or query
parameters. This metadata is part of the trajectory identity, not a display
annotation.

`run_config.json` and `prompt.txt` preserve the exact backend-neutral task
configuration and initial prompt. `hidden_truth.json` preserves the scorer's
generated world, while `trajectory/workspace_manifest.json` records the exact
skill/reference files exposed to the agent and their hashes. These are input
exports, not additional score signals.

The manifest also contains `artifact_inventory`, which records the actual
relative path, byte size, and SHA-256 (for files up to 64 MiB) of every exported
artifact. Missing files remain visible as expected-but-not-present entries on a
partial run. `run_timing.json` separates logical provider turns from physical
provider attempts; normalized CLI turn artifacts include retries in both the
attempt count and active-time total.

The raw trajectory is backend-specific: Codex, Claude Code, OpenClaw, and
Hermes write one JSON artifact per turn under `trajectory/<backend>/`. Hermes additionally copies its native session,
terminal, and agent logs under `hermes_runtime/`; OpenClaw preserves its
gateway log and native SQLite state under `openclaw_runtime/`. Claude Code and
Codex likewise copy native session transcripts under `claude_runtime/` and
`codex_runtime/`, respectively. Token and context observations remain in the
`telemetry/` directory and are never borrowed from another run.

The analysis sidecars and self-contained report are written under `analysis/`.
All JSON, CSV, HTML, and native-runtime copies use replace-on-complete writes,
so an interruption cannot leave a newly written export looking valid while it
is only partially persisted.
