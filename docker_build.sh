#!/usr/bin/env bash
set -euo pipefail

docker build \
  --build-arg USER_ID="$(id -u)" \
  --build-arg GROUP_ID="$(id -g)" \
  --build-arg USER_NAME="$(id -un)" \
  -t vendor-onboarding-eval \
  "$@" \
  .
