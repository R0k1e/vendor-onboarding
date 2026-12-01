#!/usr/bin/env bash
set -euo pipefail

# A shell (or a command) in the running vendor-onboarding-eval container, from
# which all four agent harnesses (claude, codex, hermes, openclaw) and the
# inference gateway are launched.
#
# No proxy is configured by default. If your network needs one, export
# HTTP_PROXY/HTTPS_PROXY (and optionally NO_PROXY) on the host before calling
# this script; they are passed through as-is. Loopback is always added to
# NO_PROXY because the inference gateway listens on 127.0.0.1 inside the
# container and that hop must never go through a proxy.

# The repo is bind-mounted at its own host path, so the workdir is the repo root
# whatever directory the script is invoked from.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# -t only when there is a terminal to allocate: `docker exec -it` fails when
# stdin is not a terminal (CI, a pipe, `$(...)`).
args=(docker exec -i -w "$REPO_ROOT")
if [[ -t 0 && -t 1 ]]; then
  args+=(-t)
fi

proxy_set=0
for name in HTTP_PROXY HTTPS_PROXY http_proxy https_proxy; do
  if [[ -n "${!name:-}" ]]; then
    args+=(-e "$name=${!name}")
    proxy_set=1
  fi
done
if (( proxy_set )); then
  no_proxy_value="localhost,127.0.0.1,::1${NO_PROXY:+,$NO_PROXY}"
  args+=(-e "NO_PROXY=$no_proxy_value" -e "no_proxy=$no_proxy_value")
fi

exec "${args[@]}" vendor-onboarding-eval "${@:-bash}"
