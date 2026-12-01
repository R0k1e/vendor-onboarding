#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${VENDOR_GATEWAY_STATE_DIR:-$REPO_ROOT/.runtime/gateway}"
PID_FILE="$STATE_DIR/gateway.pid"
LOG_FILE="${VENDOR_GATEWAY_LOG:-$STATE_DIR/gateway.log}"
DESCRIPTOR="${VENDOR_GATEWAY_DESCRIPTOR:-$REPO_ROOT/.vendor-onboarding-eval-gateway.json}"
COMMAND="${1:-status}"

if [[ -n "${VENDOR_GATEWAY_PYTHON:-}" ]]; then
  PYTHON_COMMAND=("$VENDOR_GATEWAY_PYTHON")
else
  # Use the locked project environment by default. The ambient macOS python
  # does not necessarily contain the gateway's runtime dependencies (httpx),
  # which otherwise makes a valid checkout fail before it can write a
  # descriptor. Callers may still provide an explicit interpreter.
  PYTHON_COMMAND=(uv run --frozen python)
fi

running() {
  [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

case "$COMMAND" in
  start)
    if running; then
      echo "gateway already running (pid $(cat "$PID_FILE"))"
      exit 0
    fi
    # Which model this gateway serves. Every request is served by that model's
    # entry in config/provider.yml (upstream API, provider model id, and the
    # environment variable holding the API key).
    MODEL="${VENDOR_GATEWAY_CONFIG_MODEL:-${VENDOR_MODEL:-}}"
    MODEL_CONFIG="${VENDOR_GATEWAY_MODEL_CONFIG:-${VENDOR_PROVIDER_CONFIG:-$REPO_ROOT/config/provider.yml}}"
    if [[ -z "$MODEL" ]]; then
      echo "set VENDOR_MODEL to a model name from config/provider.yml" >&2
      exit 2
    fi
    if [[ ! -f "$MODEL_CONFIG" ]]; then
      echo "$MODEL_CONFIG not found; copy config/provider.example.yml to config/provider.yml and fill in the model ids" >&2
      exit 2
    fi
    # API keys may live in .env (never committed); load it for this process only.
    if [[ -f "$REPO_ROOT/.env" ]]; then
      set -a
      # shellcheck disable=SC1091
      source "$REPO_ROOT/.env"
      set +a
    fi
    mkdir -p "$STATE_DIR"
    rm -f "$DESCRIPTOR"
    # A gateway restart is part of benchmark resume. Keep earlier request
    # receipts in the same run so final token/call/cost totals cover both
    # sides of the restart instead of silently shrinking to the last process.
    nohup "${PYTHON_COMMAND[@]}" -m eval_framework.backends.inference_gateway \
      --host "${VENDOR_GATEWAY_HOST:-127.0.0.1}" \
      --port "${VENDOR_GATEWAY_PORT:-8788}" \
      --model-config "$MODEL_CONFIG" \
      --model "$MODEL" \
      --descriptor "$DESCRIPTOR" \
      ${VENDOR_GATEWAY_TRACE:+--trace} \
      >>"$LOG_FILE" 2>&1 &
    pid=$!
    echo "$pid" >"$PID_FILE"
    for _ in $(seq 1 100); do
      [[ -f "$DESCRIPTOR" ]] && break
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    if [[ ! -f "$DESCRIPTOR" ]]; then
      echo "gateway failed to become ready; inspect $LOG_FILE" >&2
      exit 1
    fi
    chmod 600 "$DESCRIPTOR"
    echo "gateway ready (pid $pid, descriptor $DESCRIPTOR)"
    ;;
  stop)
    if running; then
      kill "$(cat "$PID_FILE")"
      wait "$(cat "$PID_FILE")" 2>/dev/null || true
    fi
    rm -f "$PID_FILE" "$DESCRIPTOR"
    echo "gateway stopped"
    ;;
  restart)
    "$0" stop
    "$0" start
    ;;
  status)
    if running; then
      echo "gateway running (pid $(cat "$PID_FILE"))"
    else
      echo "gateway stopped"
      exit 1
    fi
    ;;
  *)
    echo "usage: $0 {start|stop|restart|status}" >&2
    exit 2
    ;;
esac
