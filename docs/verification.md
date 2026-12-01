# Verification

## State-machine gates

```bash
uv run python scripts/vendor_onboarding_verify.py --json        # all gates, about 7 minutes
uv run python scripts/vendor_onboarding_verify.py --gate <name> # one gate
```

The command needs no model and no API key and prints one `{name, passed, detail}`
record per gate. All 29 gates pass and the command exits 0.

The gates cover deterministic event semantics, visible-history derivability,
atomic-edge coverage, closure totality, prefix stability, pressure behavior,
causal attribution, slot delivery, provider-health classification, and the
benchmark knob semantics.

These are the semantic proof gates. A paid/live smoke is an integration check
of the model, harness, mailbox transport, and state-machine driver; because the
model is nondeterministic, it is not used as the oracle for state-machine
correctness. A live result is accepted with:

```bash
uv run python scripts/validate_vendor_onboarding_result.py path/to/result.json \
    --expected-days 14 --expected-seed 9828 --smoke-gate
```

That online gate requires the trajectory/provenance export and validates the
observed run through the benchmark's result contract.

## Agent-visible atomic-edge gate

The behavioral edge gate gives a fresh Codex turn only the release skill, the visible
event prefix, and the current event. Reports use the production text format and production
parser; Action and Report results are recorded separately. It needs a running inference
gateway (and spends API budget):

```bash
VENDOR_MODEL=<model> bash scripts/inference_gateway.sh start
uv run python scripts/vendor_onboarding_codex_edge_gate.py \
  --output-dir eval_results/vendor_onboarding/atomic-edge \
  --model <model> \
  --workers 5
```

This is capability coverage for every one of the 117 atomic edges, not a claim that a
nondeterministic model will produce a perfect Action pass on every sample.

## Baseline release identities

```bash
python3 scripts/verify_baseline_versions.py
```

This probes the Claude Code and Codex binaries the runner would use. It also
checks the OpenClaw and Hermes revisions, reports unexpected checkout changes,
and verifies the Hermes patch. Use `--skip-sources` to check just the installed
CLIs. Add `--check-images` to check whether the locked Docker image exists.

## State-machine pytest suite

```bash
uv run pytest -q \
  eval_framework/test_vendor_onboarding_machine.py \
  eval_framework/test_vendor_onboarding_satisfiability.py \
  eval_framework/test_vendor_onboarding_atomic_edges.py \
  eval_framework/test_vendor_onboarding_scorer.py \
  eval_framework/test_vendor_onboarding_policy.py \
  eval_framework/test_vendor_onboarding_discipline.py
```

## Runtime-contract suite

```bash
uv run pytest -q \
  eval_framework/test_agent_session_protocol_matrix.py \
  eval_framework/test_backend_contract_alignment.py \
  eval_framework/test_observability.py
```

## Paper tapes

```bash
uv run pytest -q eval_framework/test_paper_tapes.py
```

Regenerates the three 14-day tapes of the paper (seeds 9828, 1007, 4242; lambda 7,
W 20, d 0.7) with `scripts/generate_tape.py` and checks their SHA-256 digests
against the values listed in the README.

## Environment-limited tests

The full suite runs on a macOS or Linux host with `uv run pytest -q`. Tests that
need the Linux `bubblewrap` sandbox (`bwrap`), a locally installed harness CLI,
or an OpenClaw checkout with its dependencies skip with an explicit reason when
those are absent. Inside the project container (`./docker_exec.sh`) they run:

```bash
./docker_exec.sh bash -lc 'python3 -m pytest -q -p no:cacheprovider'
```
