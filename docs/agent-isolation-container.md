# The `vendor-onboarding-eval` container

One image, `vendor-onboarding-eval`, runs all four agent harnesses — Claude Code,
Codex, Hermes and OpenClaw — together with the inference gateway and the test
suite. There is no per-harness image, build target or entrypoint.

```bash
python3 scripts/setup_baselines.py   # clone OpenClaw and Hermes at the locked revisions
bash docker_build.sh                 # build vendor-onboarding-eval
bash docker_run.sh                   # start it, then provision the two source baselines
./docker_exec.sh                     # a shell in the repo root inside the container
```

Unless `VENDOR_BASELINES_ROOT` is set, the source checkouts live under
`.runtime/baselines/`.

## Why a container

Every agent process runs inside a [bubblewrap](https://github.com/containers/bubblewrap)
namespace built by `isolated_agent_command()` in `eval_framework/runtime/workspace.py`.
The namespace contains only the harness's own home (mounted at `/<backend>`) and the
agent workspace (mounted at `/workspace`); the evaluator's transport, hidden truth and
the rest of the run directory are absent, not merely unreadable. Model-requested shell
commands additionally run through `install_agent_tool_shell()`, an inner namespace that
holds only the workspace. There is no fallback: without `bwrap` on `PATH` a harness
session raises

```
RuntimeError: interactive agent baselines require bubblewrap filesystem isolation
```

bubblewrap is Linux-only, which is why live runs (and the isolation tests) run in
this container. On macOS the rest of the test suite runs on the host; the tests
that need `bwrap` are skipped there.

## What the image provides

| Component | Version | Where | Why |
| --- | --- | --- | --- |
| bubblewrap, uidmap | ubuntu 22.04 | `/usr/bin` | the sandbox |
| socat | ubuntu 22.04 | `/usr/bin/socat` | Claude Code's own sandbox probe requires it |
| CPython | 3.13.14 (matches `.python-version`) | `/usr/local/lib/uv-python` | evaluator and gateway |
| CPython | 3.11 | `/usr/local/lib/uv-python` | the Hermes checkout pins 3.11 in `.python-version` |
| uv | 0.12.2 | `/usr/local/bin/uv` | dependency management |
| Node.js | v24.19.0 | `/usr/local/bin/node`, `/usr/bin/node` | Claude Code, Codex, OpenClaw |
| Claude Code | 2.1.263 (npm) | `/usr/local/bin/claude` | claude harness |
| Codex | 0.153.4 (npm) | `/usr/local/bin/codex` | codex harness |
| codex-linux-sandbox | alias of the codex binary | `/usr/local/bin`, `/usr/bin` | `codex sandbox` |
| pnpm | 11.15.1 via corepack | user `COREPACK_HOME` | OpenClaw's package manager |
| himalaya | v1.2.0 | `/usr/local/bin/himalaya` | the mail CLI every harness uses |
| project venv | from `uv.lock` | `/usr/local/lib/vo-venv` | on `PATH`; includes pytest |

Placement under `/usr` is deliberate. `isolated_agent_command()` binds `/usr`, `/bin`,
`/lib`, `/lib64` and `/etc` read-only into the namespace, so interpreters and CLIs
installed there are visible to every sandboxed process at their own paths; anything
under `/opt` would be a dangling link inside the namespace. `/usr/bin/node` exists
because Codex's namespace `PATH` omits `/usr/local/bin` while the npm `codex` shim
starts with `#!/usr/bin/env node`. `codex-linux-sandbox` is published on that `PATH`
because the benchmark's Codex permission profile pins `PATH`, so the alias directory
Codex would normally generate is not reachable.

The mail CLI is the unmodified `himalaya` binary with an ordinary `config.toml`
(`provision_agent_mailbox()` in `eval_framework/runtime/mailbox_runtime.py`). The
benchmark mailbox is local and disposable, so its per-run password is not a secret
worth hiding; every harness runs the same binary with the same command grammar.

## Build time vs run time

Everything above is installed at build time. The image carries nothing for OpenClaw
and Hermes, because both are source checkouts under `.runtime/baselines/`, i.e. inside
the bind mount; anything baked into the image at that path would be hidden by the
mount. `docker_run.sh` therefore provisions them at run time, idempotently:

* **OpenClaw**: `corepack pnpm install --frozen-lockfile`, then
  `node scripts/run-node.mjs --version` to warm the TypeScript build into `dist/`. The
  build must happen here because during a run the checkout is mounted read-only into
  the agent namespace.
* **Hermes**: a container-private virtualenv at
  `~/.cache/vendor-onboarding-eval/hermes-venv` created with
  `uv sync --frozen --no-install-project --extra web --extra messaging`; the
  checkout itself is loaded through `PYTHONPATH`. (`aiohttp`, needed by Hermes's API
  server platform, comes from those extras.)

Set `VENDOR_SKIP_BASELINE_DEPS=1` to start the container without provisioning, and
`HERMES_PYPI_INDEX=<url>` to use a package-index mirror for the Hermes environment.

`.dockerignore` excludes `.runtime/`: nothing under it is read at build time, and a
provisioned OpenClaw `node_modules` alone is about 2 GB of build context.

`UV_PROJECT_ENVIRONMENT=/usr/local/lib/vo-venv` keeps the container's environment out
of the bind mount, so a host `.venv` (e.g. a macOS one) is never overwritten.

## Running bubblewrap inside Docker

The container user is unprivileged (its effective capability set is empty), so bwrap
uses an unprivileged user namespace. The launcher uses these Docker options:

```
-d
--net=host
--security-opt seccomp=unconfined
--security-opt systempaths=unconfined
--security-opt apparmor=unconfined
-v "$PWD:$PWD"
-v "$baselines_root:$baselines_root"  # when the checkout directory exists
-w "$PWD"
-e "VENDOR_BASELINES_ROOT=$baselines_root"
-e CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
--name vendor-onboarding-eval
```

Host networking lets the harnesses reach the loopback mail world and gateway.
The security options permit namespace syscalls, a fresh procfs mount, and
bubblewrap's mount operations, respectively. Bubblewrap creates its own PID
namespace and the harnesses use ordinary container IPC.

## Credentials and network

No secret is baked into the image or written into the repository. Harnesses never
receive a provider API key: each one is given only the inference gateway's URL and
its per-process token (see `docs/inference_gateway.md`). The gateway reads the
provider key from the environment variable named in `config/provider.yml`, normally
set in `.env`.

No proxy is configured. If your network needs one, export `HTTP_PROXY`/`HTTPS_PROXY`
before `./docker_exec.sh`; they are passed into the container and loopback is added
to `NO_PROXY`, because the hop to the gateway on `127.0.0.1` must stay direct. The
Docker build uses the public npm registry; `--build-arg NPM_REGISTRY=<mirror>` picks
another.

## Running the isolation tests

```bash
./docker_exec.sh bash -lc 'python3 -m pytest -p no:cacheprovider \
    eval_framework/test_agent_filesystem_isolation.py \
    eval_framework/test_agent_tool_shell_isolation.py \
    eval_framework/test_canonical_agent_paths.py'
```

Outside the container these tests skip the cases that need `bwrap` (or a locally
installed harness CLI) with an explicit reason.

## Docker Desktop / macOS notes

* The repository is bind-mounted at its own host path, so paths in run artifacts are
  the same inside and outside the container.
* A macOS host user has GID 20, which ubuntu assigns to `dialout`; the Dockerfile
  reuses whichever group owns the host GID so bind-mounted files stay owned by the
  host user.
* Do not add a `-v /:/host` mount: on Linux it would hand every host file to the
  agent CLIs this container exists to isolate.
