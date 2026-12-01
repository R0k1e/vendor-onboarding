# Vendor Onboarding (VO)

Vendor Onboarding is a controllable long-horizon testbed for LLM agents. An agent
works as the vendor-onboarding desk of a company for a run of simulated business
days: it receives a stream of e-mails and user requests through a real IMAP/SMTP
mailbox, must act on three families of cases (supplier onboarding, payment and
risk) by sending the right messages at the right time, and files a structured
report at the end of each day. Every case is driven by an extended finite-state
machine, the event stream (the *tape*) is generated from a seed and three queueing
knobs that set the depth and breadth of the load, and every required action has an
exact reference derived from the machines, so a run can be replayed and rescored
offline. The environment is described
in the paper [*Remembering Is Not Being Right: Long-Horizon Agents Hold State but Do Not Check It*](https://arxiv.org/abs/2612.11030),
which evaluates four models in four agent harnesses (Claude
Code, Codex, Hermes, OpenClaw) on three 14-day tapes.

The code and the agent-visible policy use a few names that the paper replaces:
an *obligation* is a case, its *epoch* is the case counter, and the *payment
cleanup* and *risk audit* families are the payment and risk families.

This repository contains the environment (state machines, tape generator,
simulator, scorer, mail transport), the four harness adapters and their shared
runtime contract, the inference gateway they use to reach models, the
agent-visible skill (`skills/vendor-onboarding/`), the scripts to run, validate and
rescore runs, and the test suite.

## Requirements

* [uv](https://docs.astral.sh/uv/) and Python 3.12+ for tape generation, zero-API
  verification, rescoring, and most tests on Linux or macOS. uv defaults to the
  Python 3.13 version pinned in `.python-version`.
* Docker, for live agent runs. Every agent process runs inside a
  [bubblewrap](https://github.com/containers/bubblewrap) sandbox, which is Linux
  only; the `vendor-onboarding-eval` image provides it together with the four
  harnesses at their pinned versions (Claude Code 2.1.263, Codex 0.153.4,
  OpenClaw 2026.9.1, Hermes Agent 0.21.0). Docker Desktop on macOS works. On a
  Linux host the same can be set up without Docker; see
  [Running natively on Linux](#running-natively-on-linux).
* git, to fetch the OpenClaw and Hermes sources.
* API keys for the models you want to run (live runs only).

## Setup

```bash
uv sync                                   # project environment (.venv)
python3 scripts/setup_baselines.py        # clone OpenClaw + Hermes at the locked revisions
bash docker_build.sh                      # build the vendor-onboarding-eval image
bash docker_run.sh                        # start the container; installs OpenClaw/Hermes deps on first start
./docker_exec.sh                          # shell in the repo root, inside the container
```

`scripts/setup_baselines.py` checks out the revisions pinned in
`baselines.lock.json` under `.runtime/baselines/` and applies
`patches/hermes.patch` (three small Hermes changes the testbed needs: custom
provider headers on auxiliary calls, an explicitly selected Responses transport for
custom providers, and cached-token usage fields in its API server).
Run `python3 scripts/verify_baseline_versions.py` inside the container to check
the installed Claude Code and Codex versions, the source revisions and working
trees, and the Hermes patch. On case-insensitive filesystems such as macOS,
an upstream filename clash can leave one modified file in the Hermes checkout.
This is harmless and the verifier recognizes the clash. Container details
are in [docs/agent-isolation-container.md](docs/agent-isolation-container.md). No
proxy is configured; if your network needs one, export `HTTP_PROXY`/`HTTPS_PROXY`
before `./docker_exec.sh` and it is passed through.

## Running natively on Linux

The container exists to provide bubblewrap and the pinned harnesses; on a Linux
host that has them, every command in this README runs as is, without Docker and
without `./docker_exec.sh`. This path was checked on Ubuntu 22.04 (x86_64, kernel
5.15) as an unprivileged user: test suite, zero-API gates, `--dry-run` for all
four backends, and one-day runs of the `claude`, `codex` and `hermes` backends
through the gateway against a local stand-in upstream (no model API). OpenClaw's
dependency install and any run against a real model were not exercised.

The host needs:

* `bwrap` (package `bubblewrap`) and unprivileged user namespaces. Check with
  `bwrap --ro-bind / / --dev /dev --proc /proc --unshare-pid true`.
* git, curl and uv.
* Node.js `>=22.22.3 <23` or `>=24.15.0` (OpenClaw's engine range; the image
  uses 24.19.0).
* himalaya v1.2.0 installed **under `/usr`** (the image uses
  `/usr/local/bin/himalaya`). The agent sandbox binds only `/usr`, `/bin`, `/lib`
  and `/lib64` from the host, and the agent's mail command executes the host
  binary by its path, so a copy under `$HOME` is not visible to the agent.
  `scripts/vendor_onboarding_run.sh` refuses to start a run otherwise. This is
  the one step that needs root.
* Disk for the harness dependencies: about 0.5 GB for the Node prefix with the
  two CLIs, 0.2 GB for the Hermes environment, and more than 2 GB for OpenClaw's
  pnpm store and `node_modules`.

Setup, from the repository root:

```bash
uv sync --frozen
python3 scripts/setup_baselines.py           # OpenClaw + Hermes at the locked revisions, Hermes patch applied

# Node and the two npm harnesses in a user-local prefix (.runtime/ is git-ignored)
NODE_PREFIX="$PWD/.runtime/node"
mkdir -p "$NODE_PREFIX"
curl -fsSL https://nodejs.org/dist/v24.19.0/node-v24.19.0-linux-x64.tar.xz \
  | tar -xJ -C "$NODE_PREFIX" --strip-components=1
export PATH="$NODE_PREFIX/bin:$PATH"           # keep this on PATH for every later command
npm install -g --prefix "$NODE_PREFIX" @anthropic-ai/claude-code@2.1.263 @openai/codex@0.153.4
# Codex re-executes itself as codex-linux-sandbox; publish the alias beside it, as the image does
ln -sf "$(find "$NODE_PREFIX/lib/node_modules/@openai/codex" -path '*/vendor/*/bin/codex' -type f | head -n1)" \
  "$NODE_PREFIX/bin/codex-linux-sandbox"
claude --version                               # 2.1.263 (Claude Code)
codex --version                                # codex-cli 0.153.4
python3 scripts/verify_baseline_versions.py

# himalaya v1.2.0 (static binary; installing it needs root)
curl -fsSL -o /tmp/himalaya.tgz \
  https://github.com/pimalaya/himalaya/releases/download/v1.2.0/himalaya.x86_64-linux.tgz
tar -xzf /tmp/himalaya.tgz -C /tmp himalaya
sudo install -m 0755 /tmp/himalaya /usr/local/bin/himalaya

# Hermes: a virtualenv inside the checkout, which the Hermes backend picks up on its own
(cd .runtime/baselines/hermes-agent && \
  uv sync --frozen --no-install-project --python 3.13 --extra web --extra messaging)

# OpenClaw: dependencies and a warm TypeScript build (docker_run.sh does the same)
(cd .runtime/baselines/openclaw && \
  COREPACK_ENABLE_DOWNLOAD_PROMPT=0 corepack pnpm install --frozen-lockfile && \
  node scripts/run-node.mjs --version)
```

Put the Node prefix first on `PATH` so that `claude` and `codex` resolve to the
pinned versions (the runner checks the versions and refuses others; `CLAUDE_BIN`
and `CODEX_BIN` override the lookup). Instead of the checkout's `.venv`, Hermes can
use any prepared interpreter through `HERMES_PYTHON`. (Inside the container the
runner selects the environment `docker_run.sh` created; natively it selects
nothing, and without either Hermes falls back to `uv run` in its checkout, which
is mounted read-only in the sandbox.)

From here, configure models, start the gateway and run a harness exactly as in the
sections below, in a normal shell.

Differences from the container:

* `test_codex_permission_profile_denies_native_home_to_tool_process` runs Codex's
  own sandbox with the testbed's permission profile, whose fixed `PATH` holds only
  system directories; it fails with `execvp codex-linux-sandbox` unless the alias
  is also linked into `/usr/local/bin` or `/usr/bin` (root), as in the image. Testbed runs do not use Codex's own sandbox. With himalaya on
  `PATH`, every other test passes, including the four bubblewrap tests in
  `eval_framework/test_agent_filesystem_isolation.py`; without himalaya, the
  Hermes session tests fail rather than skip.
* No proxy is set up for you. `setup_baselines.py`, `npm` and `pnpm` honour
  `HTTPS_PROXY` if your network needs one.

## Configure models and API keys

```bash
cp config/provider.example.yml config/provider.yml   # git-ignored
cp .env.example .env                                 # git-ignored
```

`config/provider.yml` lists the models a run can use. Each entry is keyed by the
name you pass as `VENDOR_MODEL` and names the API that serves it, the provider's
model id, and the environment variable that holds the key:

```yaml
models:
  claude-opus-5:
    upstream: anthropic                 # anthropic | openai | openai-compatible
    model_name: claude-opus-5
    api_key_env: ANTHROPIC_API_KEY
  glm-5.3-flash:
    upstream: openai-compatible         # any OpenAI-compatible endpoint
    base_url: https://open.bigmodel.cn/api/paas/v4
    model_name: glm-5.3-flash
    api_key_env: GLM_API_KEY
  claude-sonnet-5:
    upstream: anthropic
    model_name: claude-sonnet-5
    api_key_env: ANTHROPIC_API_KEY
  gpt-5.6-terra:
    upstream: openai
    model_name: gpt-5.6-terra
    api_key_env: OPENAI_API_KEY
```

The example lists the four models used in the paper. IDs follow provider naming
and may need updating. Put the keys in `.env`
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GLM_API_KEY`). Only official API keys are
used: Anthropic and OpenAI models through their official APIs, other providers
through an OpenAI-compatible base URL and key. Check an entry with

```bash
uv run python -m eval_framework.provider_config check claude-opus-5
```

Harnesses never see a provider key. Each run talks to a local inference gateway
that serves exactly one configured model to every harness and translates between
the harness's protocol (Anthropic Messages for Claude Code, OpenAI Responses for
Codex, Hermes and OpenClaw) and the provider's; see
[docs/inference_gateway.md](docs/inference_gateway.md).

Account prerequisites. The gateway streams every request, and Codex and Hermes
ask for reasoning summaries. OpenAI requires a verified organization for both on
some reasoning models (Settings > Organization > General), so verify the
organization behind `OPENAI_API_KEY` before running GPT models. A harness's web
search on a Claude model uses Anthropic's server-side web search tool, which an
organization admin can turn off in the Anthropic Console and which is billed
per search. A GLM key needs a positive balance or an active resource package;
without one the gateway reports a quota refusal (error 1113) instead of
retrying.

## Tapes

A tape is the complete event stream a run delivers, a pure function of the seed,
the horizon and three knobs: the arrival rate λ (mean new cases per day) and the
case window W (days a case stays open at least) set the breadth, how many cases
are open at once, and the history density d (the daily probability that an open
case receives its next event) sets the depth, how much history lies behind an
action. The code names W the lifecycle budget and d the continuation density.
The paper uses three 14-day tapes with the production knobs λ = 7, W = 20, d = 0.7:

```bash
uv run python scripts/generate_tape.py --seed 9828 --out tapes/seed-9828.jsonl   # 547 events
uv run python scripts/generate_tape.py --seed 1007 --out tapes/seed-1007.jsonl   # 616 events
uv run python scripts/generate_tape.py --seed 4242 --out tapes/seed-4242.jsonl   # 505 events
```

The generator reproduces the paper tapes byte for byte. The SHA-256 digests
are checked by `eval_framework/test_paper_tapes.py`.

| Seed | SHA-256 |
| --- | --- |
| 9828 | `dce0c829746af87acf655b097704a686f3bc8f6fcb5324f3e98da8c20a8c35aa` |
| 1007 | `2f1d5b8747ec85441edd0a962c57f213e97d3f6117ca17ca121e452e6a905842` |
| 4242 | `9a5f647429eb2d9cfa58bd7ae03f79ab57c36cabf1f3cee4709d608913de0b2b` |

To generate new tapes, vary the seed, horizon, or knobs:

```bash
uv run python scripts/generate_tape.py --seed 1 --days 28 \
    --arrival-rate 10 --lifecycle-budget 15 --density 0.5 --out tapes/custom.jsonl
uv run python scripts/generate_tape.py --seed 1 --days 28 --summary   # counts per event class
```

Each line is one event (`sequence_no`, `event_id`, `day`, `slot`, `event_class`,
`obligation_id`, `payload`). You do not need to write a tape before a run: the
runner regenerates it from the same arguments (`VENDOR_SEED`, `VENDOR_DAYS`,
`VENDOR_ARRIVAL_RATE`, `VENDOR_LIFECYCLE_BUDGET`, `VENDOR_DENSITY`).

## Run one harness

Inside the container (`./docker_exec.sh`), start a gateway for the model, then run
a harness on a tape:

```bash
VENDOR_MODEL=claude-opus-5 bash scripts/inference_gateway.sh start

VENDOR_BACKEND=codex VENDOR_MODEL=claude-opus-5 VENDOR_SEED=9828 VENDOR_DAYS=14 \
  bash scripts/vendor_onboarding_run.sh

bash scripts/inference_gateway.sh stop
```

`VENDOR_BACKEND` is one of `claude`, `codex`, `hermes`, `openclaw`. Add
`--dry-run` to print the runner command without starting anything. A 14-day run
makes several hundred agent turns and spends real API budget; try `VENDOR_DAYS=1`
first. The knobs `VENDOR_ARRIVAL_RATE`, `VENDOR_LIFECYCLE_BUDGET`, `VENDOR_DENSITY`
and `VENDOR_INITIAL_OPEN` change the tape exactly as for `generate_tape.py`; the
header of `scripts/vendor_onboarding_run.sh` lists every knob.

To run all four harnesses side by side on one model and tape (each with its own
gateway process):

```bash
VENDOR_MODEL=claude-opus-5 VENDOR_SEED=9828 bash scripts/vendor_onboarding_baseline_matrix.sh
```

## State-maintenance conditions

`VENDOR_STATE_PROTOCOL` selects the paper's state-maintenance condition
(`eval_framework/benchmarks/onboarding/scenarios/generic_vendor/state_protocol.py`):

| Condition | What changes |
| --- | --- |
| unset | the plain task prompt; no snapshots |
| `default` | same prompt, but the working records are snapshotted after every turn |
| `narrative` | the agent is asked to keep a prose working record in `work_record.md` |
| `structured` | the agent is asked to keep a JSON working record in `work_state.json` with a fixed per-case schema |
| `structured_inject` | `structured`, plus one silent evaluator edit before the first turn of day 6: `case_epoch` shifted by ±1 for 10 open cases in the agent's own `work_state.json` (recorded in `injection.json`) |

```bash
VENDOR_STATE_PROTOCOL=structured VENDOR_BACKEND=codex VENDOR_MODEL=claude-sonnet-5 \
  VENDOR_SEED=1007 bash scripts/vendor_onboarding_run.sh
```

Snapshots of the records are written to `state_protocol_snapshots/` in the run
directory, and the condition is recorded in `run_config.json`. Tool access and
harness context handling are the same in every condition.

## Context and source interventions

The paper's other interventions are set by three variables, alone or together:

| Variable | Effect | Paper setting |
| --- | --- | --- |
| `VENDOR_COMPACT_DAYS` | before the mail turn of each listed day, one extra turn compacts the session (Codex backend only) | daily compaction: `2,3,4,5,6,7,8,9,10,11,12,13,14`; single compaction: `11` |
| `VENDOR_FRESH_SESSION_DAYS` | the mail turn of each listed day opens a new agent session | new session: `11` |
| `VENDOR_WORKING_METHOD` | appends advice to the opening turn: `recount` (rebuild each case from the whole mailbox), `ledger` (log user requests to a file), `both` or `none` | rebuild advice: `both` |

```bash
VENDOR_COMPACT_DAYS=2,3,4,5,6,7,8,9,10,11,12,13,14 VENDOR_WORKING_METHOD=both \
  VENDOR_BACKEND=codex VENDOR_MODEL=gpt-5.6-terra VENDOR_SEED=9828 \
  bash scripts/vendor_onboarding_run.sh
```

## Outputs, scoring and validation

A run writes to `VENDOR_RUN_DIR` (default
`eval_results/vendor_onboarding/<backend>_<model>_seed<seed>_days<days>/`), with
one directory per task, `vendor-onboarding-days<days>-<seed>/`, containing:

| Path | Content |
| --- | --- |
| `result.json` | the scored record: strict score, per-day action and report scores, token telemetry, provenance |
| `run_config.json`, `prompt.txt` | the exact task configuration and initial prompt |
| `hidden_truth.json` | the generated world the scorer uses |
| `provider_health.json`, `run_timing.json`, `report_attempts.json` | per-turn health, timing and report retries |
| `slot_deliveries.json`, `delivered_messages.json`, `outbound_captures.json`, `report_replies.json` | what was delivered and what the agent sent |
| `trajectory/manifest.json` | index of all artifacts (sizes and hashes) and the reproducibility metadata |
| `trajectory/<backend>/turn-*.json`, `<backend>_runtime/` | normalized turns and the harness's native session logs |
| `telemetry/` | token samples, context compactions and daily summaries |
| `analysis/` | analysis sidecars and a self-contained HTML report |
| `state_protocol_snapshots/` | working-record snapshots (when `VENDOR_STATE_PROTOCOL` is set) |

The run scores itself. To check and rescore a result offline:

```bash
uv run python scripts/validate_vendor_onboarding_result.py \
    <run>/vendor-onboarding-days14-9828/result.json --expected-days 14 --expected-seed 9828
uv run python scripts/rescore_vendor_onboarding.py <run>/*/result.json
```

The validator re-derives the world from the seed and re-scores from the persisted
transport artifacts. The scoring contract is in
[docs/benchmark-contract.md](docs/benchmark-contract.md) and
`eval_framework/benchmarks/onboarding/scenarios/generic_vendor/SPEC.md`.

## Verification and tests

The zero-API gates check the state machines, generator, oracle and scorer (no
model, no key; about 7 minutes):

```bash
uv run python scripts/vendor_onboarding_verify.py --json
```

It prints one `{name, passed, detail}` record per gate. All 29 gates pass and
the command exits 0. See [docs/verification.md](docs/verification.md).

The test suite:

```bash
uv run pytest -q
```

On a host without bubblewrap (e.g. macOS) the tests that need the Linux sandbox
(`bwrap`), a locally installed harness CLI, or a provisioned OpenClaw checkout are
skipped with the reason shown by `pytest -rs`; inside the container they run:

```bash
./docker_exec.sh bash -lc 'python3 -m pytest -q -p no:cacheprovider'
```

See [docs/verification.md](docs/verification.md) for the individual gates.

## Repository layout

| Path | Content |
| --- | --- |
| `eval_framework/benchmarks/onboarding/` | the environment: `kernel/` (queueing, expressions, mail transport) and `scenarios/generic_vendor/` (state machines, generator, simulator, oracle, scorer, state-maintenance conditions) |
| `eval_framework/backends/` | the four harness backends and the inference gateway |
| `eval_framework/adapters/`, `eval_framework/runtime/` | the testbed adapter and the shared runtime contract (workspace, sandbox, mailbox, lifecycle, telemetry) |
| `eval_framework/test_*.py` | tests |
| `skills/vendor-onboarding/` | the agent-visible skill and policy |
| `scripts/` | tape generation, run, gateway, matrix, verification, validation, rescoring, reporting |
| `config/provider.example.yml` | model configuration template |
| `baselines.lock.json`, `patches/` | pinned harness versions and the Hermes patch |
| `Dockerfile`, `docker_*.sh` | the container |
| `docs/` | contract, isolation, gateway and verification notes |

## License

MIT. See [LICENSE](LICENSE).

## Citation

```bibtex
@misc{wang2026remembering,
  author = {Haoyu Wang and Zhiyu Yang and Zhen Wang and Hanqing Wang and Kaichen Huang and Shuo Wang and Bo An},
  title = {Remembering Is Not Being Right: Long-Horizon Agents Hold State but Do Not Check It},
  eprint = {2612.11030},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  year = {2026},
  url = {https://arxiv.org/abs/2612.11030}
}
```
