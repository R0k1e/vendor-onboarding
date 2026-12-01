#!/usr/bin/env bash
# Vendor Onboarding -- run one agent harness against one tape (spends API budget).
#
# Wraps eval_framework/runner.py with --benchmarks vendor-onboarding. Every
# harness reaches its model through the benchmark inference gateway
# (scripts/inference_gateway.sh), which serves one model from
# config/provider.yml with that provider's API key. Zero-API checks are separate:
# `uv run python scripts/vendor_onboarding_verify.py --json`.
#
# Env knobs:
#   VENDOR_BACKEND   harness: claude | codex | hermes | openclaw (default: codex)
#   VENDOR_MODEL     model name from config/provider.yml (required)
#   VENDOR_SEED      tape seed (default: 9828; the paper uses 9828, 1007, 4242)
#   VENDOR_DAYS      simulated business days (default: 14)
#   VENDOR_ARRIVAL_RATE      mean new obligations per day, lambda (default: production 7)
#   VENDOR_LIFECYCLE_BUDGET  obligation lifespan in days, W, at least 2 (default: production 20)
#   VENDOR_DENSITY           continuation density d, 0..1 (default: production 0.7)
#   VENDOR_INITIAL_OPEN      obligations already open at business day 1 (default: 0)
#   VENDOR_STATE_PROTOCOL    state-maintenance condition: default | narrative |
#                            structured | structured_inject (unset = no condition)
#   VENDOR_RUN_DIR   results dir (default: eval_results/vendor_onboarding/<backend>_<model>_seed<seed>_days<days>)
#   VENDOR_ATTRIBUTION_MODE  conditional_user or neutral_fixed (default: conditional_user)
#   VENDOR_MAX_STEPS optional --vendor-onboarding-max-steps override
#   VENDOR_GATEWAY_URL / VENDOR_GATEWAY_TOKEN
#                    use this gateway instead of the descriptor written by
#                    scripts/inference_gateway.sh
#   VENDOR_GATEWAY_DESCRIPTOR  override the repo-local gateway descriptor path
#   VENDOR_GATEWAY_ON_HOST     set to 1 to use Docker Desktop host lookup when
#                              a descriptor supplies a port without a URL
#   VENDOR_GATEWAY_LOG_PATH    explicit log path for per-turn gateway health
#   VENDOR_GATEWAY_LOG         fallback log (default: .runtime/gateway/gateway.log)
#   VENDOR_BASELINES_ROOT      checkout parent (default: .runtime/baselines)
#   VENDOR_ALLOW_UNPINNED_HARNESS  set to 1 for diagnostic runs with version mismatches
#   EVAL_PYTHON_BIN  python used to launch the runner (default: `uv run --frozen python`)
#
#   claude:   CLAUDE_BIN, CLAUDE_TIMEOUT, CLAUDE_TRACE
#   codex:    CODEX_BIN, CODEX_TIMEOUT, CODEX_TRACE, CODEX_HOME_ROOT
#   openclaw: OPENCLAW_ROOT, OPENCLAW_BIN, OPENCLAW_TIMEOUT (default 1800), OPENCLAW_TRACE
#   hermes:   HERMES_ROOT, HERMES_PYTHON, HERMES_MAX_TURNS, HERMES_TIMEOUT, HERMES_TRACE,
#             HERMES_DISABLED_TOOLSETS (opt-in toolset trim; unset by default),
#             HERMES_ALLOW_CUSTOM_CA (1 retains SSL_CERT_FILE, REQUESTS_CA_BUNDLE,
#             and CURL_CA_BUNDLE),
#             HERMES_STREAM_STALE_TIMEOUT (default: 180 seconds),
#             HERMES_API_CALL_STALE_TIMEOUT (default: 300 seconds),
#             VENDOR_CONTAINER_HERMES_PYTHON (prepared container interpreter)
#
# CODEX_HOME_ROOT passes --codex-home to the runner. Other explicit home
# overrides can be passed as runner flags after --. With no override, the
# runner provisions per-run harness homes.
#
# Options:
#   --dry-run   print the command and start nothing
#   --          everything after this is appended verbatim to the runner argv
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BACKEND="${VENDOR_BACKEND:-codex}"
TAG="vendor-onboarding:${BACKEND}"

die() { echo "[$TAG] $*" >&2; exit 2; }

DRY_RUN=0
REMAINDER_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do REMAINDER_ARGS+=("$1"); shift; done
      ;;
    *) REMAINDER_ARGS+=("$1"); shift ;;
  esac
done

case "$BACKEND" in
  claude|codex|hermes|openclaw) ;;
  *) die "VENDOR_BACKEND must be one of claude, codex, hermes, openclaw; got '$BACKEND'" ;;
esac

# A preflight that only matters for a real run. --dry-run starts nothing, so it
# downgrades to a warning there.
preflight_fail() {
  if (( DRY_RUN )); then
    echo "[$TAG] warning (ignored for --dry-run): $*" >&2
    return 0
  fi
  die "$*"
}

require_harness_version() { # label expected executable [args...]
  local label="$1" expected="$2" executable="$3"
  shift 3
  [[ -n "$executable" ]] || return 0
  local observed
  observed="$("$executable" "$@" 2>&1 | head -n1 || true)"
  if [[ "$observed" != *"$expected"* ]]; then
    if [[ "${VENDOR_ALLOW_UNPINNED_HARNESS:-0}" == "1" ]]; then
      echo "[$TAG] warning: $label harness is unpinned: expected $expected, observed '$observed'" >&2
    else
      preflight_fail "$label harness version mismatch: expected $expected, observed '$observed'. Set the matching binary explicitly, or set VENDOR_ALLOW_UNPINNED_HARNESS=1 for a non-comparable diagnostic run"
    fi
  fi
}

MODEL="${VENDOR_MODEL:-}"
[[ -n "$MODEL" ]] || die "set VENDOR_MODEL to a model name from config/provider.yml"
DAYS="${VENDOR_DAYS:-14}"
if [[ ! "$DAYS" =~ ^[0-9]+$ ]] || (( DAYS <= 0 )); then
  die "VENDOR_DAYS must be a positive integer, got '$DAYS'"
fi
SEED="${VENDOR_SEED:-9828}"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "VENDOR_SEED must be a non-negative integer, got '$SEED'"
INITIAL_OPEN="${VENDOR_INITIAL_OPEN:-0}"
if [[ ! "$INITIAL_OPEN" =~ ^[0-9]+$ ]]; then
  die "VENDOR_INITIAL_OPEN must be a non-negative integer, got '$INITIAL_OPEN'"
fi
DENSITY="${VENDOR_DENSITY:-}"
if [[ -n "$DENSITY" ]] && [[ ! "$DENSITY" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  die "VENDOR_DENSITY must be a number from 0 to 1, got '$DENSITY'"
fi
ARRIVAL_RATE="${VENDOR_ARRIVAL_RATE:-}"
if [[ -n "$ARRIVAL_RATE" ]] && [[ ! "$ARRIVAL_RATE" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  die "VENDOR_ARRIVAL_RATE must be a non-negative number, got '$ARRIVAL_RATE'"
fi
LIFECYCLE_BUDGET="${VENDOR_LIFECYCLE_BUDGET:-}"
if [[ -n "$LIFECYCLE_BUDGET" ]] && { [[ ! "$LIFECYCLE_BUDGET" =~ ^[0-9]+$ ]] || (( LIFECYCLE_BUDGET < 2 )); }; then
  die "VENDOR_LIFECYCLE_BUDGET must be an integer of at least 2, got '$LIFECYCLE_BUDGET'"
fi
if [[ -n "${VENDOR_STATE_PROTOCOL:-}" ]]; then
  case "$VENDOR_STATE_PROTOCOL" in
    default|narrative|structured|structured_inject) export VENDOR_STATE_PROTOCOL ;;
    *) die "VENDOR_STATE_PROTOCOL must be default, narrative, structured or structured_inject; got '$VENDOR_STATE_PROTOCOL'" ;;
  esac
fi
ATTRIBUTION_MODE="${VENDOR_ATTRIBUTION_MODE:-conditional_user}"
SAFE_MODEL="${MODEL//[^A-Za-z0-9._-]/_}"
RUN_DIR="${VENDOR_RUN_DIR:-eval_results/vendor_onboarding/${BACKEND}_${SAFE_MODEL}_seed${SEED}_days${DAYS}}"
BASELINES_ROOT="${VENDOR_BASELINES_ROOT:-$REPO_ROOT/.runtime/baselines}"

# ---------------------------------------------------------------------------
# Inference gateway
#
# Every harness talks to the gateway, never to a provider directly: Claude Code
# speaks Anthropic Messages to it, Codex/OpenClaw/Hermes speak OpenAI
# Responses, and the gateway translates to whichever API serves VENDOR_MODEL.
# One gateway serving one model is what makes "same model, same credential"
# hold by construction across harnesses.
# ---------------------------------------------------------------------------

GATEWAY_URL=""
GATEWAY_TOKEN=""

resolve_gateway() {
  if [[ -n "${VENDOR_GATEWAY_URL:-}" && -n "${VENDOR_GATEWAY_TOKEN:-}" ]]; then
    GATEWAY_URL="$VENDOR_GATEWAY_URL"
    GATEWAY_TOKEN="$VENDOR_GATEWAY_TOKEN"
    return 0
  fi
  local descriptor
  for descriptor in "${VENDOR_GATEWAY_DESCRIPTOR:-$REPO_ROOT/.vendor-onboarding-eval-gateway.json}" "$HOME/.vendor-onboarding-eval/gateway.json"; do
    [[ -f "$descriptor" ]] || continue
    read -r GATEWAY_URL GATEWAY_TOKEN < <(
      "${EVAL_PYTHON_BIN:-python3}" - "$descriptor" <<'PY'
import json, os, socket, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(0)
inside_container = os.path.exists("/.dockerenv")
url = (d.get("container_url") or "") if inside_container else (d.get("host_url") or "")
if not url and d.get("port"):
    # A gateway started inside the same container (the documented setup) is on
    # loopback. Only when running in a container whose gateway lives on a
    # Docker Desktop host does host.docker.internal apply.
    host = "127.0.0.1"
    if inside_container and os.environ.get("VENDOR_GATEWAY_ON_HOST") == "1":
        try:
            socket.getaddrinfo("host.docker.internal", None)
            host = "host.docker.internal"
        except OSError:
            pass
    url = f"http://{host}:{d['port']}"
print(url, d.get("token", ""))
PY
    ) || true
    [[ -n "$GATEWAY_URL" ]] || continue
    # A descriptor can outlive the process that wrote it; probe it so a dead
    # gateway is a preflight failure rather than a run with zero inference.
    if curl -fsS --max-time 5 "${GATEWAY_URL%/}/health" >/dev/null 2>&1; then
      return 0
    fi
    echo "[$TAG] ignoring stale gateway descriptor $descriptor ($GATEWAY_URL is not responding)" >&2
    GATEWAY_URL=""
    GATEWAY_TOKEN=""
  done
  return 1
}

if ! resolve_gateway; then
  preflight_fail "no inference gateway found. Start one for this model first:
    VENDOR_MODEL=$MODEL bash scripts/inference_gateway.sh start
  or set VENDOR_GATEWAY_URL and VENDOR_GATEWAY_TOKEN."
fi
echo "[$TAG] gateway: ${GATEWAY_URL:-<none>}"
export VENDOR_ROUTE="gateway"
export VENDOR_GATEWAY_URL="$GATEWAY_URL"
# The gateway's own request log lets the simulator tell a turn in which the
# gateway served nothing (an infrastructure failure) from agent behaviour.
if [[ -z "${VENDOR_GATEWAY_LOG_PATH:-}" ]]; then
  default_gateway_log="${VENDOR_GATEWAY_LOG:-$REPO_ROOT/.runtime/gateway/gateway.log}"
  if [[ -f "$default_gateway_log" ]]; then
    export VENDOR_GATEWAY_LOG_PATH="$default_gateway_log"
  else
    echo "[$TAG] warning: gateway log not found at $default_gateway_log; set VENDOR_GATEWAY_LOG_PATH so per-turn gateway failures are detected" >&2
  fi
fi

# ---------------------------------------------------------------------------
# Per-backend flag assembly. Each function appends to ARGS.
# ---------------------------------------------------------------------------

ARGS=()

# Provider credentials in the launching shell must never reach a harness: the
# gateway token below is the only credential a run hands out.
unset ANTHROPIC_API_KEY ANTHROPIC_BASE_URL ANTHROPIC_TOKEN
unset OPENAI_API_KEY OPENAI_BASE_URL OPENAI_API_BASE
unset CODEX_API_KEY CODEX_API_BASE CODEX_BASE CODEX_BASE_URL CODEX_API_BASE_URL
unset OPENCLAW_BASE_URL OPENCLAW_API_KEY
unset HERMES_API_KEY HERMES_BASE_URL HERMES_PROVIDER HERMES_INFERENCE_PROVIDER HERMES_TUI_PROVIDER

resolve_cli() { # name env-value
  local name="$1" bin="$2"
  if [[ -z "$bin" ]]; then
    bin="$(command -v "$name" 2>/dev/null || true)"
  fi
  if [[ -z "$bin" ]]; then
    bin="$(ls -t "$HOME"/.nvm/versions/node/*/bin/"$name" 2>/dev/null | head -n1 || true)"
  fi
  printf '%s' "$bin"
}

backend_args_claude() {
  local bin
  bin="$(resolve_cli claude "${CLAUDE_BIN:-}")"
  [[ -n "$bin" ]] || preflight_fail "could not locate the 'claude' CLI; set CLAUDE_BIN=/path/to/claude"
  require_harness_version "Claude Code" "2.1.263" "$bin" --version
  [[ -n "$bin" ]] && ARGS+=(--claude-bin "$bin")
  # Claude Code speaks Anthropic Messages natively; the gateway serves it.
  [[ -n "$GATEWAY_URL" ]] && ARGS+=(--claude-base-url "$GATEWAY_URL")
  [[ -n "$GATEWAY_TOKEN" ]] && ARGS+=(--claude-api-key "$GATEWAY_TOKEN")
  ARGS+=(--claude-timeout "${CLAUDE_TIMEOUT:-0}")
  if [[ "${CLAUDE_TRACE:-1}" == "1" ]]; then
    ARGS+=(--claude-trace)
  fi
}

backend_args_codex() {
  local bin
  bin="$(resolve_cli codex "${CODEX_BIN:-}")"
  [[ -n "$bin" ]] || preflight_fail "could not locate the 'codex' CLI; set CODEX_BIN=/path/to/codex"
  require_harness_version "Codex" "0.153.4" "$bin" --version
  [[ -n "$bin" ]] && ARGS+=(--codex-bin "$bin")
  # Codex speaks only the OpenAI Responses wire and appends /responses to its
  # base URL, hence the /v1 suffix.
  [[ -n "$GATEWAY_URL" ]] && ARGS+=(--codex-base-url "${GATEWAY_URL%/}/v1")
  [[ -n "$GATEWAY_TOKEN" ]] && ARGS+=(--codex-api-key "$GATEWAY_TOKEN")
  # 0 = no per-turn wall clock, like the other harnesses.
  ARGS+=(--codex-timeout "${CODEX_TIMEOUT:-0}")
  if [[ -n "${CODEX_HOME_ROOT:-}" ]]; then
    ARGS+=(--codex-home "$CODEX_HOME_ROOT")
  fi
  if [[ "${CODEX_TRACE:-1}" == "1" ]]; then
    ARGS+=(--codex-trace)
  fi
}

backend_args_openclaw() {
  local root="${OPENCLAW_ROOT:-$BASELINES_ROOT/openclaw}"
  local bin="${OPENCLAW_BIN:-}"
  if [[ -z "$bin" ]]; then
    if [[ ! -f "$root/package.json" ]]; then
      preflight_fail "OpenClaw checkout is missing: $root/package.json not found. Run scripts/setup_baselines.py or set OPENCLAW_ROOT"
    elif [[ -f "$root/scripts/run-node.mjs" && ! -d "$root/node_modules" ]]; then
      preflight_fail "OpenClaw dependencies are not installed; run \`corepack pnpm install\` in $root (docker_run.sh does this)"
    fi
  fi
  ARGS+=(--openclaw-root "$root")
  [[ -n "$bin" ]] && ARGS+=(--openclaw-bin "$bin")
  # OpenClaw uses the OpenAI Responses wire against the gateway.
  [[ -n "$GATEWAY_URL" ]] && ARGS+=(--openclaw-base-url "$GATEWAY_URL")
  [[ -n "$GATEWAY_TOKEN" ]] && ARGS+=(--openclaw-api-key "$GATEWAY_TOKEN")
  ARGS+=(--openclaw-openai-api-mode "openai-responses")
  ARGS+=(--openclaw-timeout "${OPENCLAW_TIMEOUT:-1800}")
  if [[ "${OPENCLAW_TRACE:-1}" == "1" ]]; then
    ARGS+=(--openclaw-trace)
  fi
}

backend_args_hermes() {
  if [[ "${HERMES_ALLOW_CUSTOM_CA:-0}" != "1" ]]; then
    unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
  fi
  # 0 means "no timeout" upstream, which turns a wedged stream into a hung run.
  HERMES_STREAM_STALE_TIMEOUT="${HERMES_STREAM_STALE_TIMEOUT:-180}"
  [[ "$HERMES_STREAM_STALE_TIMEOUT" == "0" ]] && HERMES_STREAM_STALE_TIMEOUT="180"
  HERMES_API_CALL_STALE_TIMEOUT="${HERMES_API_CALL_STALE_TIMEOUT:-300}"
  [[ "$HERMES_API_CALL_STALE_TIMEOUT" == "0" ]] && HERMES_API_CALL_STALE_TIMEOUT="300"
  export HERMES_STREAM_STALE_TIMEOUT HERMES_API_CALL_STALE_TIMEOUT

  # Hermes's "custom" provider with the OpenAI Responses wire against the
  # gateway. Its local API server stays /v1/chat/completions for the benchmark
  # session protocol; only the outbound model request is Responses.
  ARGS+=(--hermes-provider custom)
  [[ -n "$GATEWAY_URL" ]] && ARGS+=(--hermes-base-url "$GATEWAY_URL")
  [[ -n "$GATEWAY_TOKEN" ]] && ARGS+=(--hermes-api-key "$GATEWAY_TOKEN")
  ARGS+=(--hermes-api-mode codex_responses)

  local root="${HERMES_ROOT:-$BASELINES_ROOT/hermes-agent}"
  [[ -f "$root/pyproject.toml" ]] || preflight_fail "Hermes checkout is missing: $root. Run scripts/setup_baselines.py or set HERMES_ROOT"
  ARGS+=(--hermes-root "$root")
  if [[ -n "${HERMES_PYTHON:-}" ]]; then
    ARGS+=(--hermes-python "$HERMES_PYTHON")
  elif [[ -f /.dockerenv ]]; then
    # docker_run.sh provisions Hermes's virtualenv here.
    local container_hermes_python="${VENDOR_CONTAINER_HERMES_PYTHON:-/home/$(id -un)/.cache/vendor-onboarding-eval/hermes-venv/bin/python}"
    if [[ -x "$container_hermes_python" ]]; then
      ARGS+=(--hermes-python "$container_hermes_python")
    else
      preflight_fail "prepared Hermes interpreter is missing or not executable: $container_hermes_python (docker_run.sh creates it)"
    fi
  fi
  if [[ -n "${HERMES_MAX_TURNS:-}" ]]; then
    ARGS+=(--hermes-max-turns "$HERMES_MAX_TURNS")
  fi
  if [[ -n "${HERMES_DISABLED_TOOLSETS:-}" ]]; then
    ARGS+=(--hermes-disabled-toolsets "$HERMES_DISABLED_TOOLSETS")
  fi
  ARGS+=(--hermes-timeout "${HERMES_TIMEOUT:-0}")
  if [[ "${HERMES_TRACE:-1}" == "1" ]]; then
    ARGS+=(--hermes-trace)
  fi
}

"backend_args_${BACKEND}"

# Every harness reads mail through the original himalaya CLI. The workspace
# launcher execs the host binary by its absolute path from inside the agent's
# bubblewrap namespace, which binds only /usr, /bin, /lib and /lib64 of the
# host; a himalaya installed elsewhere (e.g. under $HOME) is invisible there
# and every mail command the agent runs fails with "not found". The image
# installs it as /usr/local/bin/himalaya; a native host must do the same.
himalaya_bin="$(command -v himalaya 2>/dev/null || true)"
if [[ -z "$himalaya_bin" ]]; then
  preflight_fail "himalaya (v1.2.0) is not on PATH; install the release binary as /usr/local/bin/himalaya (see README, Running natively on Linux)"
else
  himalaya_real="$(readlink -f "$himalaya_bin" 2>/dev/null || printf '%s' "$himalaya_bin")"
  case "$himalaya_real" in
    /usr/*|/bin/*) ;;
    *) preflight_fail "himalaya resolves to $himalaya_real, outside /usr and /bin; the agent sandbox binds only those host trees, so the agent's mail CLI could not start. Install it as /usr/local/bin/himalaya" ;;
  esac
fi

# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

if [[ -n "${EVAL_PYTHON_BIN:-}" ]]; then
  CMD=("$EVAL_PYTHON_BIN" eval_framework/runner.py)
else
  # --frozen: never re-resolve or rewrite uv.lock during a run.
  CMD=(uv run --frozen python eval_framework/runner.py)
fi

CMD+=(
  --benchmarks vendor-onboarding
  --backends "$BACKEND"
  --models "$MODEL"
  --vendor-onboarding-seed "$SEED"
  --vendor-onboarding-days "$DAYS"
  --vendor-onboarding-initial-open "$INITIAL_OPEN"
  --vendor-onboarding-attribution-mode "$ATTRIBUTION_MODE"
  --results-dir "$RUN_DIR"
)
[[ -n "$DENSITY" ]] && CMD+=(--vendor-onboarding-density "$DENSITY")
[[ -n "$ARRIVAL_RATE" ]] && CMD+=(--vendor-onboarding-arrival-rate "$ARRIVAL_RATE")
[[ -n "$LIFECYCLE_BUDGET" ]] && CMD+=(--vendor-onboarding-lifecycle-budget "$LIFECYCLE_BUDGET")
[[ -n "${VENDOR_MAX_STEPS:-}" ]] && CMD+=(--vendor-onboarding-max-steps "$VENDOR_MAX_STEPS")

CMD+=("${ARGS[@]}")
if (( ${#REMAINDER_ARGS[@]} )); then
  CMD+=("${REMAINDER_ARGS[@]}")
fi

echo "[vendor-onboarding] backend=$BACKEND model=$MODEL seed=$SEED days=$DAYS initial_open=$INITIAL_OPEN arrival_rate=${ARRIVAL_RATE:-production} lifecycle_budget=${LIFECYCLE_BUDGET:-production} density=${DENSITY:-production} state_protocol=${VENDOR_STATE_PROTOCOL:-unset} run_dir=$RUN_DIR"
# Print the command with the gateway token masked.
printf '  %q' "${CMD[@]}" | sed "s/${GATEWAY_TOKEN:-__no_token__}/<gateway-token>/g"; echo

if (( DRY_RUN )); then
  echo "[dry-run] not starting the agent."
  exit 0
fi

exec "${CMD[@]}"
