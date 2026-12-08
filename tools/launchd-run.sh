#!/bin/bash
# LaunchAgent entrypoint for vllm-proxy.
# Resolves STRATA_UBUNTU_KEY before exec so Ubuntu upstream auth works.
set -euo pipefail

ROOT="/Users/zaedinzeng/projects/responses-vllm-proxy"
export CONFIG_PATH="${CONFIG_PATH:-$ROOT/config.yaml}"
export PATH="/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:/usr/bin:/bin"

if [ -z "${STRATA_UBUNTU_KEY:-}" ]; then
  KEY_FILE="${HOME}/.claude/strata-api-key"
  if [ -f "$KEY_FILE" ]; then
    STRATA_UBUNTU_KEY="$(tr -d '\n' < "$KEY_FILE")"
  fi
fi

if [ -z "${STRATA_UBUNTU_KEY:-}" ]; then
  SETTINGS="${HOME}/.claude/settings.json"
  if [ -f "$SETTINGS" ]; then
    STRATA_UBUNTU_KEY="$(
      /usr/bin/python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["env"]["ANTHROPIC_AUTH_TOKEN"])' "$SETTINGS" 2>/dev/null \
        || /opt/homebrew/bin/python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["env"]["ANTHROPIC_AUTH_TOKEN"])' "$SETTINGS" 2>/dev/null \
        || true
    )"
  fi
fi

if [ -z "${STRATA_UBUNTU_KEY:-}" ]; then
  echo "ERROR: STRATA_UBUNTU_KEY unresolved (need ~/.claude/strata-api-key or settings.json ANTHROPIC_AUTH_TOKEN)" >&2
  exit 1
fi

export STRATA_UBUNTU_KEY
exec "$ROOT/target/release/vllm-proxy"
