#!/usr/bin/env bash
# Run the four agent harnesses against Vendor Onboarding and report them side by side.
#
# Each harness gets its own inference-gateway process by default (all serving the
# same VENDOR_MODEL from config/provider.yml); VENDOR_GATEWAY_SCOPE=shared uses
# one gateway that you started yourself. One summary at the end says which runs
# completed and validated.
#
# Run inside the container:
#
#     bash docker_build.sh && bash docker_run.sh && ./docker_exec.sh
#     VENDOR_MODEL=<model> bash scripts/vendor_onboarding_baseline_matrix.sh
#
# Knobs:
#   VENDOR_BACKENDS   space-separated subset (default: claude codex hermes openclaw)
#   VENDOR_DAYS       simulated days per run (default: 14)
#   VENDOR_MODEL      model name from config/provider.yml (required)
#   VENDOR_SEED       tape seed (default: 9828)
#   VENDOR_MATRIX_DIR results root (default: eval_results/vendor_onboarding/matrix-<utc>)
#   VENDOR_GATEWAY_SCOPE per-backend (default) or shared
#   VENDOR_MAX_PARALLEL  run at most this many harnesses at once (default: 0 = all)
#   (every other VENDOR_* knob of scripts/vendor_onboarding_run.sh is passed through,
#    e.g. VENDOR_STATE_PROTOCOL, VENDOR_ARRIVAL_RATE, VENDOR_LIFECYCLE_BUDGET, VENDOR_DENSITY)
set -uo pipefail

TAG="vendor-matrix"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

die() { echo "[$TAG] $*" >&2; exit 2; }

BACKENDS="${VENDOR_BACKENDS:-claude codex hermes openclaw}"
DAYS="${VENDOR_DAYS:-14}"
MODEL="${VENDOR_MODEL:-}"
[[ -n "$MODEL" ]] || die "set VENDOR_MODEL to a model name from config/provider.yml"
export VENDOR_MODEL="$MODEL"
SEED="${VENDOR_SEED:-9828}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MATRIX_DIR="${VENDOR_MATRIX_DIR:-eval_results/vendor_onboarding/matrix-$STAMP}"

[[ "$DAYS" =~ ^[0-9]+$ ]] || die "VENDOR_DAYS must be an integer, got '$DAYS'"

USE_GATEWAY=1

GATEWAY_SCOPE="${VENDOR_GATEWAY_SCOPE:-per-backend}"
if [[ "$GATEWAY_SCOPE" != "per-backend" && "$GATEWAY_SCOPE" != "shared" ]]; then
  die "VENDOR_GATEWAY_SCOPE must be per-backend or shared, got '$GATEWAY_SCOPE'"
fi

# In shared mode the caller must have started the resident gateway. In per-backend mode the
# matrix starts its own gateway processes below, so a stale/missing resident descriptor is fine.
if (( USE_GATEWAY )) && [[ "$GATEWAY_SCOPE" == "shared" ]] && [[ -z "${VENDOR_GATEWAY_URL:-}" ]]; then
  if [[ ! -f "$REPO_ROOT/.vendor-onboarding-eval-gateway.json" && ! -f "$HOME/.vendor-onboarding-eval/gateway.json" ]]; then
    die "no inference gateway descriptor found. Run: scripts/inference_gateway.sh start"
  fi
fi

if ! command -v bwrap >/dev/null 2>&1; then
  die "bubblewrap is missing; the CLI baselines need it. Run this inside the container (./docker_exec.sh)"
fi

# Resolve the interpreter once, and hand it to the per-run script too.
#
# The image already carries a synced environment; use it when it is there rather
# than having `uv run` install the project on every call.
if [[ -z "${EVAL_PYTHON_BIN:-}" ]] && python -c "import eval_framework" >/dev/null 2>&1; then
  EVAL_PYTHON_BIN="$(command -v python)"
  export EVAL_PYTHON_BIN
fi
PY="${EVAL_PYTHON_BIN:-}"
if [[ -z "$PY" ]]; then
  PY_CMD=(uv run --frozen python)
else
  PY_CMD=("$PY")
fi
echo "[$TAG] interpreter: ${PY_CMD[*]}"

mkdir -p "$MATRIX_DIR"
SUMMARY="$MATRIX_DIR/summary.tsv"
printf 'backend\tstatus\tscore\tdays_completed\tdetail\n' > "$SUMMARY"

echo "[$TAG] backends=[$BACKENDS] days=$DAYS model=$MODEL seed=$SEED"
echo "[$TAG] results: $MATRIX_DIR"

# Resolve a gateway pair from a descriptor. In per-backend mode the descriptor is private to one
# child and is never shared with another child. In shared mode this is used once for the batch.
GATEWAY_CHECK_URL=""
GATEWAY_BATCH_TOKEN=""
gateway_pair_from_descriptor() {
  local descriptor="$1"
  local url token
  url=""
  token=""
  read -r url token < <(
    "${PY_CMD[@]}" - "$descriptor" <<'PY'
import json, os, socket, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(0)
inside_container = os.path.exists("/.dockerenv")
# Same rule as vendor_onboarding_run.sh: container_url is the launcher's to
# publish and the Gateway no longer guesses one, so its absence inside a
# container means "resolve it here", not "use host_url".
url = (d.get("container_url") or "") if inside_container else (d.get("host_url") or "")
if not url and d.get("port"):
    # On Docker Desktop a container's 127.0.0.1 is its own loopback, never the
    # host's, even under --net=host; host.docker.internal is the bridge back.
    # On native Linux --net=host really does share the host's network, and
    # host.docker.internal need not resolve at all.  Ask, do not assume.
    fallback_host = "127.0.0.1"
    if inside_container:
        try:
            socket.getaddrinfo("host.docker.internal", None)
            fallback_host = "host.docker.internal"
        except OSError:
            pass
    url = f"http://{fallback_host}:{d['port']}"
print(url, d.get("token", ""))
PY
  ) || true
  [[ -n "$url" && -n "$token" ]] || return 1
  GATEWAY_CHECK_URL="$url"
  GATEWAY_BATCH_TOKEN="$token"
}

resolve_batch_gateway() {
  if [[ -n "${VENDOR_GATEWAY_URL:-}" && -n "${VENDOR_GATEWAY_TOKEN:-}" ]]; then
    GATEWAY_CHECK_URL="$VENDOR_GATEWAY_URL"
    GATEWAY_BATCH_TOKEN="$VENDOR_GATEWAY_TOKEN"
    return 0
  fi
  local descriptor
  for descriptor in "$REPO_ROOT/.vendor-onboarding-eval-gateway.json" "$HOME/.vendor-onboarding-eval/gateway.json"; do
    [[ -f "$descriptor" ]] || continue
    gateway_pair_from_descriptor "$descriptor" && return 0
  done
  return 1
}

gateway_batch_is_healthy() {
  curl -fsS --max-time 5 "$GATEWAY_CHECK_URL/health" >/dev/null 2>&1 && \
    curl -fsS --max-time 5 \
      -H "x-api-key: $GATEWAY_BATCH_TOKEN" \
      "$GATEWAY_CHECK_URL/v1/gateway/provenance" >/dev/null 2>&1
}

if (( USE_GATEWAY )); then
  if [[ "$GATEWAY_SCOPE" == "shared" ]]; then
    resolve_batch_gateway || die "gateway descriptor is missing URL/token"
    export VENDOR_GATEWAY_URL="$GATEWAY_CHECK_URL"
    export VENDOR_GATEWAY_TOKEN="$GATEWAY_BATCH_TOKEN"
    gateway_batch_is_healthy || die "gateway is not healthy/authenticated at $GATEWAY_CHECK_URL"
    echo "[$TAG] shared gateway selected; monitoring it for the full batch"
  else
    echo "[$TAG] per-backend gateways selected; the four CLI baselines will not share a gateway process"
  fi
fi

overall=0
summary_finalized=0

# Backends run concurrently. They share nothing that needs serialising: each gets
# its own run dir, its own mail world on ephemeral ports, and its own agent
# runtime tree. What they *do* share is the provider's rate limit for the API
# key, so VENDOR_MAX_PARALLEL throttles without going back to serial.
MAX_PARALLEL="${VENDOR_MAX_PARALLEL:-0}"   # 0 = no limit
[[ "$MAX_PARALLEL" =~ ^[0-9]+$ ]] || die "VENDOR_MAX_PARALLEL must be an integer, got '$MAX_PARALLEL'"

pids=()
all_pids=()
gateway_monitor_pid=""
gateway_backends=""
gateway_root="$MATRIX_DIR/gateways"

gateway_python="${VENDOR_GATEWAY_PYTHON:-}"
if [[ -z "$gateway_python" ]]; then
  if [[ -n "${EVAL_PYTHON_BIN:-}" ]]; then
    gateway_python="$EVAL_PYTHON_BIN"
  elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    gateway_python="$REPO_ROOT/.venv/bin/python"
  else
    gateway_python="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
  fi
fi
[[ -n "$gateway_python" ]] || die "could not resolve a Python interpreter for per-backend gateways"

gateway_descriptor_path() { printf '%s/gateways/%s/descriptor.json' "$MATRIX_DIR" "$1"; }
gateway_url_path() { printf '%s/gateways/%s/url' "$MATRIX_DIR" "$1"; }
gateway_token_path() { printf '%s/gateways/%s/token' "$MATRIX_DIR" "$1"; }

start_backend_gateway() {
  local backend="$1"
  local state="$gateway_root/$backend"
  local descriptor="$state/descriptor.json"
  local log="$state/gateway.log"
  mkdir -p "$state"
  VENDOR_GATEWAY_STATE_DIR="$state" \
  VENDOR_GATEWAY_DESCRIPTOR="$descriptor" \
  VENDOR_GATEWAY_LOG="$log" \
  VENDOR_GATEWAY_PYTHON="$gateway_python" \
  VENDOR_GATEWAY_PORT=0 \
    bash scripts/inference_gateway.sh start >"$state/start.log" 2>&1 \
    || die "$backend gateway failed to start; inspect $state/start.log and $log"
  local url token
  GATEWAY_CHECK_URL=""
  GATEWAY_BATCH_TOKEN=""
  gateway_pair_from_descriptor "$descriptor" || die "$backend gateway descriptor is missing URL/token"
  url="$GATEWAY_CHECK_URL"
  token="$GATEWAY_BATCH_TOKEN"
  printf '%s\n' "$url" >"$(gateway_url_path "$backend")"
  printf '%s\n' "$token" >"$(gateway_token_path "$backend")"
  chmod 600 "$(gateway_url_path "$backend")" "$(gateway_token_path "$backend")"
  curl -fsS --max-time 5 "$url/health" >/dev/null 2>&1 || die "$backend gateway is not healthy at $url"
  curl -fsS --max-time 5 -H "x-api-key: $token" "$url/v1/gateway/provenance" >/dev/null 2>&1 \
    || die "$backend gateway is not authenticated at $url"
  gateway_backends="${gateway_backends:+$gateway_backends }$backend"
  echo "[$TAG] $backend gateway ready at $url"
}

stop_backend_gateways() {
  local backend state descriptor log
  [[ "$GATEWAY_SCOPE" == "per-backend" ]] || return 0
  for backend in $gateway_backends; do
    state="$gateway_root/$backend"
    descriptor="$state/descriptor.json"
    log="$state/gateway.log"
    VENDOR_GATEWAY_STATE_DIR="$state" \
    VENDOR_GATEWAY_DESCRIPTOR="$descriptor" \
    VENDOR_GATEWAY_LOG="$log" \
      bash scripts/inference_gateway.sh stop >/dev/null 2>&1 || true
  done
}

kill_tree() {
  local root="$1" child
  while read -r child; do
    [[ -n "$child" ]] || continue
    kill_tree "$child"
  done < <(ps -eo pid=,ppid= | awk -v parent="$root" '$2 == parent {print $1}')
  kill -TERM "$root" 2>/dev/null || true
}

write_partial_summary() {
  [[ "$summary_finalized" -eq 0 ]] || return 0
  local partial_summary="$SUMMARY.partial"
  local backend run_dir log rc elapsed result detail status score completed

  {
    printf 'backend\tstatus\tscore\tdays_completed\tdetail\n'
    for backend in $BACKENDS; do
      run_dir="$MATRIX_DIR/$backend"
      log="$MATRIX_DIR/$backend.log"
      rc="$(cat "$MATRIX_DIR/$backend.rc" 2>/dev/null || true)"
      elapsed="$(cat "$MATRIX_DIR/$backend.elapsed" 2>/dev/null || true)"
      result="$(find "$run_dir" -name result.json -print -quit 2>/dev/null || true)"

      if [[ -n "$result" ]]; then
        read -r status score completed detail < <(
          "${PY_CMD[@]}" - "$result" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(
    d.get("status", "?"),
    d.get("score") if d.get("score") is not None else "-",
    d.get("completed_through_day", "-"),
    (str(d.get("infrastructure_error") or "").splitlines() or [""])[0][:110] or "-",
)
PYEOF
        )
        printf '%s\t%s\t%s\t%s\t%s\n' \
          "$backend" "${status:-?}" "${score:--}" "${completed:--}" "${detail:--}"
      elif [[ -n "$rc" ]]; then
        detail="$(grep -aoE '(Error|error|Traceback|refus[a-z]*)[^\n]{0,110}' "$log" | tail -1 || true)"
        printf '%s\t%s\t%s\t%s\t%s\n' \
          "$backend" "no_result" "-" "-" "${detail:-see $log (rc=$rc, ${elapsed:-?}s)}"
      else
        printf '%s\t%s\t%s\t%s\t%s\n' \
          "$backend" "interrupted" "-" "-" "launcher exited before backend finished; see $log"
      fi
    done
  } > "$partial_summary"
  mv "$partial_summary" "$SUMMARY"
  summary_finalized=1
}

cleanup_matrix() {
  local rc=$?
  if [[ -n "$gateway_monitor_pid" ]]; then
    kill "$gateway_monitor_pid" 2>/dev/null || true
  fi
  local child_pid
  for child_pid in "${all_pids[@]:-}"; do
    kill_tree "$child_pid"
  done
  stop_backend_gateways
  write_partial_summary
  return "$rc"
}
trap 'exit 143' TERM INT
trap cleanup_matrix EXIT

monitor_gateway() {
  local failed_checks=0
  local failure_grace="${VENDOR_GATEWAY_FAILURE_GRACE:-3}"
  while kill -0 "$$" 2>/dev/null; do
    sleep 5
    local unhealthy=""
    if [[ "$GATEWAY_SCOPE" == "shared" ]]; then
      gateway_batch_is_healthy || unhealthy="shared"
    else
      local backend url token
      for backend in $gateway_backends; do
        url="$(cat "$(gateway_url_path "$backend")" 2>/dev/null || true)"
        token="$(cat "$(gateway_token_path "$backend")" 2>/dev/null || true)"
        if [[ -z "$url" || -z "$token" ]] || \
           ! curl -fsS --max-time 5 "$url/health" >/dev/null 2>&1 || \
           ! curl -fsS --max-time 5 -H "x-api-key: $token" "$url/v1/gateway/provenance" >/dev/null 2>&1; then
          unhealthy="${unhealthy:+$unhealthy,}$backend"
        fi
      done
    fi
    if [[ -z "$unhealthy" ]]; then
      failed_checks=0
      continue
    fi
    failed_checks=$((failed_checks + 1))
    if (( failed_checks >= failure_grace )); then
      printf '%s\n' "gateway became unavailable or rejected its token: $unhealthy" \
        >> "$MATRIX_DIR/gateway.failure"
      if [[ "$GATEWAY_SCOPE" == "shared" ]]; then
        echo "[$TAG] shared gateway failed during the batch; stopping dependent backends" >&2
        kill -TERM "$$" 2>/dev/null || true
        return 1
      fi
      # With per-backend gateways the affected runner owns retry/failure
      # classification.  Do not turn one gateway outage into collateral
      # interruption of the other independent baselines.
      echo "[$TAG] gateway failed for $unhealthy; unaffected backends continue" >&2
      failed_checks=0
    fi
    echo "[$TAG] gateway check failed for $unhealthy ($failed_checks/$failure_grace); allowing a transient restart" >&2
  done
}

if (( USE_GATEWAY )) && [[ "$GATEWAY_SCOPE" == "per-backend" ]]; then
  for backend in $BACKENDS; do
    start_backend_gateway "$backend"
  done
fi

if (( USE_GATEWAY )); then
  monitor_gateway &
  gateway_monitor_pid=$!
fi

run_one() {
  local backend="$1"
  local run_dir="$MATRIX_DIR/$backend"
  local log="$MATRIX_DIR/$backend.log"
  local started elapsed rc
  started="$(date -u +%s)"
  if (( USE_GATEWAY )) && [[ "$GATEWAY_SCOPE" == "per-backend" ]]; then
    local backend_url backend_token
    backend_url="$(cat "$(gateway_url_path "$backend")")"
    backend_token="$(cat "$(gateway_token_path "$backend")")"
    VENDOR_BACKEND="$backend" \
    VENDOR_DAYS="$DAYS" \
    VENDOR_MODEL="$MODEL" \
    VENDOR_SEED="$SEED" \
    VENDOR_RUN_DIR="$run_dir" \
    VENDOR_GATEWAY_URL="$backend_url" \
    VENDOR_GATEWAY_TOKEN="$backend_token" \
    VENDOR_GATEWAY_LOG_PATH="$gateway_root/$backend/gateway.log" \
      bash scripts/vendor_onboarding_run.sh >"$log" 2>&1
  else
    VENDOR_BACKEND="$backend" \
    VENDOR_DAYS="$DAYS" \
    VENDOR_MODEL="$MODEL" \
    VENDOR_SEED="$SEED" \
    VENDOR_RUN_DIR="$run_dir" \
      bash scripts/vendor_onboarding_run.sh >"$log" 2>&1
  fi
  rc=$?
  elapsed=$(( $(date -u +%s) - started ))
  # Written per backend rather than printed inline: with runs interleaved an
  # ordered log is a fiction, so the summary is assembled after every child exits.
  printf '%s\n' "$rc" > "$MATRIX_DIR/$backend.rc"
  printf '%s\n' "$elapsed" > "$MATRIX_DIR/$backend.elapsed"
  echo "[$TAG] $backend: finished (rc=$rc, ${elapsed}s)"
}

for backend in $BACKENDS; do
  echo "[$TAG] ===== $backend (started) ====="
  run_one "$backend" &
  run_pid="$!"
  pids+=("$run_pid")
  all_pids+=("$run_pid")
  if (( MAX_PARALLEL > 0 )) && (( ${#pids[@]} >= MAX_PARALLEL )); then
    wait "${pids[0]}" 2>/dev/null || true
    pids=("${pids[@]:1}")
  fi
done
for pid in "${pids[@]}"; do
  wait "$pid" 2>/dev/null || true
done

for backend in $BACKENDS; do
  run_dir="$MATRIX_DIR/$backend"
  log="$MATRIX_DIR/$backend.log"
  rc="$(cat "$MATRIX_DIR/$backend.rc" 2>/dev/null || echo '?')"
  elapsed="$(cat "$MATRIX_DIR/$backend.elapsed" 2>/dev/null || echo '?')"
  result="$(find "$run_dir" -name result.json -print -quit 2>/dev/null || true)"

  if [[ -z "$result" ]]; then
    # No result.json at all means the run never reached scoring -- a launch or
    # infrastructure failure, not a low-scoring agent. Say which.
    detail="$(grep -aoE '(Error|error|Traceback|refus[a-z]*)[^\n]{0,110}' "$log" | tail -1 || true)"
    printf '%s\t%s\t%s\t%s\t%s\n' "$backend" "no_result" "-" "-" "${detail:-see $log}" >> "$SUMMARY"
    echo "[$TAG] $backend: NO RESULT (rc=$rc, ${elapsed}s) -- $log"
    overall=1
    continue
  fi

  read -r status score completed detail < <(
    "${PY_CMD[@]}" - "$result" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(
    d.get("status", "?"),
    d.get("score") if d.get("score") is not None else "-",
    d.get("completed_through_day", "-"),
    (str(d.get("infrastructure_error") or "").splitlines() or [""])[0][:110] or "-",
)
PYEOF
  )

  printf '%s\t%s\t%s\t%s\t%s\n' "$backend" "$status" "$score" "$completed" "$detail" >> "$SUMMARY"
  echo "[$TAG] $backend: status=$status score=$score days=$completed (${elapsed}s)"

  if [[ "$status" != "ok" ]]; then
    overall=1
    continue
  fi

  # A run that scores is not yet a run that is trustworthy: the validator re-derives
  # the world and re-scores from persisted transport artifacts.
  if "${PY_CMD[@]}" scripts/validate_vendor_onboarding_result.py \
       "$result" --expected-days "$DAYS" --expected-seed "$SEED" \
       >"$MATRIX_DIR/$backend.validate.log" 2>&1; then
    echo "[$TAG] $backend: validator OK"
  else
    echo "[$TAG] $backend: VALIDATOR FAILED -- $MATRIX_DIR/$backend.validate.log"
    sed -i.bak "s|^$backend\t$status|$backend\tvalidator_failed|" "$SUMMARY" 2>/dev/null || true
    rm -f "$SUMMARY.bak"
    overall=1
  fi
done
summary_finalized=1

echo
echo "[$TAG] ===== summary ====="
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
echo
if (( overall == 0 )); then
  echo "[$TAG] all requested baselines completed $DAYS days and validated."
else
  echo "[$TAG] at least one baseline is not deliverable; see $MATRIX_DIR"
fi
exit "$overall"
