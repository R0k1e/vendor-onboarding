#!/usr/bin/env bash
set -euo pipefail

# What follows is the whole reason bubblewrap can run *inside* this container.
# The container user is unprivileged (its CapEff is all zeros), so bwrap has to
# use an unprivileged user namespace -- which is why neither --privileged nor
# --cap-add SYS_ADMIN appears here: capabilities are irrelevant to a non-root
# user.  The security options below allow it to create that namespace.
security_opts=(
  # Docker's default seccomp profile blocks the namespace syscalls bwrap needs.
  --security-opt seccomp=unconfined
  # Docker masks paths under /proc; that makes the existing procfs not "fully
  # visible", so the kernel refuses to let an unprivileged userns mount a fresh
  # one ("bwrap: Can't mount proc on /newroot/proc: Operation not permitted").
  --security-opt systempaths=unconfined
  # Docker's default AppArmor profile (docker-default) denies the mount(2)
  # syscall outright, independent of seccomp/capabilities/namespaces -- bwrap
  # needs it to remount / as a slave mount before it can set up its sandbox
  # ("bwrap: Failed to make / slave: Permission denied"). Neither of the two
  # options above touches AppArmor, so it has to be disabled separately.
  --security-opt apparmor=unconfined
)

baselines_root="${VENDOR_BASELINES_ROOT:-$PWD/.runtime/baselines}"
baseline_mount=()
if [[ -d "$baselines_root" ]]; then
  baseline_mount=(-v "$baselines_root":"$baselines_root")
fi

# This launcher owns one disposable container with a fixed name.  Re-running
# it is how a rebuilt image or repaired dependency provisioner takes effect; leaving an older same-name container in place made
# `docker run` fail before the Hermes/OpenClaw runtime checks below ever ran.
if docker container inspect vendor-onboarding-eval >/dev/null 2>&1; then
  echo "[docker_run] replacing existing vendor-onboarding-eval container" >&2
  docker rm -f vendor-onboarding-eval >/dev/null
fi

docker run -d \
  --net=host \
  "${security_opts[@]}" \
  -v "$PWD":"$PWD" \
  "${baseline_mount[@]}" \
  -w "$PWD" \
  -e "VENDOR_BASELINES_ROOT=$baselines_root" \
  -e CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 \
  --name vendor-onboarding-eval \
  vendor-onboarding-eval \
  tail -f /dev/null

# ---------------------------------------------------------------------------
# Baseline dependencies: build time vs run time
#
# The image carries everything that lives under /usr -- node, the claude and codex
# CLIs, two CPython builds, uv, himalaya, bubblewrap, socat.  It deliberately
# carries *nothing* for openclaw and hermes, because both backends locate their
# dependencies by a path inside the checkout:
#
#   openclaw_backend.py  requires <openclaw_root>/node_modules
#   hermes_backend.py    uses a prepared Hermes virtualenv
#
# and both checkouts live under .runtime/baselines/, i.e. inside the bind mount above.  A
# `pnpm install` baked into the image at that path is invisible the moment the
# mount lands on top of it, so these two are the one thing that *must* be done at
# run time, into the mount.  It is also what makes
# test_openclaw_workspace_only_policy_passes_vendored_config_schema stop skipping:
# that test names .runtime/baselines/openclaw/node_modules literally.
#
# Idempotent: each step is skipped when its marker already exists.  Set
# VENDOR_SKIP_BASELINE_DEPS=1 to start the container without provisioning.
# ---------------------------------------------------------------------------
if [[ "${VENDOR_SKIP_BASELINE_DEPS:-0}" == "1" ]]; then
  echo "[vendor-onboarding-eval] VENDOR_SKIP_BASELINE_DEPS=1 -- .runtime/baselines/ left untouched" >&2
  exit 0
fi

in_container() { docker exec -w "$PWD" vendor-onboarding-eval bash -lc "$1"; }

openclaw_root="$baselines_root/openclaw"
if [[ -f "$openclaw_root/package.json" ]]; then
  if [[ ! -d "$openclaw_root/node_modules" ]]; then
    echo "[vendor-onboarding-eval] installing openclaw dependencies (a few minutes)" >&2
    in_container "cd '$openclaw_root' && corepack pnpm install --frozen-lockfile"
  fi
  # scripts/run-node.mjs compiles TypeScript into <root>/dist on first use.  During
  # a real run the checkout is bind-mounted *read-only* into the agent namespace
  # (OPENCLAW_CHECKOUT_MOUNT), so that build must already have happened -- warm it
  # here, where the tree is still writable.  `--version` is the cheapest command
  # that goes through the full build path.
  if [[ ! -d "$openclaw_root/dist" ]]; then
    echo "[vendor-onboarding-eval] warming the openclaw TypeScript build" >&2
    in_container "cd '$openclaw_root' && node scripts/run-node.mjs --version"
  fi
fi

hermes_root="$baselines_root/hermes-agent"
hermes_runtime="/home/$(id -un)/.cache/vendor-onboarding-eval/hermes-venv"
# Optional package-index mirror for the Hermes environment (default: PyPI).
hermes_index_env=""
if [[ -n "${HERMES_PYPI_INDEX:-}" ]]; then
  hermes_index_env="UV_DEFAULT_INDEX='$HERMES_PYPI_INDEX'"
fi
hermes_needs_sync=0
if [[ -f "$hermes_root/pyproject.toml" ]]; then
  if ! docker exec vendor-onboarding-eval test -x "$hermes_runtime/bin/python"; then
    hermes_needs_sync=1
  elif ! docker exec vendor-onboarding-eval "$hermes_runtime/bin/python" -c "import aiohttp, openai" >/dev/null 2>&1; then
    # Hermes reaches the gateway over the OpenAI Responses wire, so check the
    # modules that route needs rather than the optional Anthropic provider.
    hermes_needs_sync=1
  fi
fi
if (( hermes_needs_sync )); then
  # UV_PROJECT_ENVIRONMENT is set image-wide to /usr/local/lib/vo-venv so that the
  # *root* project never syncs into the mount. Hermes gets a container-private
  # environment as well: the bind-mounted checkout may be shared with a macOS
  # host, whose native .venv binaries cannot execute in Linux.
  #
  # The benchmark needs the API server plus aiohttp-based gateway support.  Do
  # not install upstream's `all` extra here: it also pulls Matrix encryption and
  # python-olm, which requires an unrelated native toolchain and is not exposed
  # to the agent.
  #
  # Hermes 0.21.0 keeps the Anthropic SDK in its optional `anthropic` extra.
  # The benchmark routes Hermes over the OpenAI Responses wire, so that extra
  # is not installed. The locked dependencies are synced into the
  # container-private environment without installing the project itself;
  # Hermes loads the checkout through PYTHONPATH at runtime.
  echo "[vendor-onboarding-eval] creating the hermes virtualenv (a few minutes)" >&2
  in_container "cd '$hermes_root' && UV_PROJECT_ENVIRONMENT='$hermes_runtime' $hermes_index_env uv sync --frozen --no-install-project --python 3.13 --extra web --extra messaging"
fi

echo "[vendor-onboarding-eval] ready -- ./docker_exec.sh for a shell" >&2
