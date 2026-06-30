#!/usr/bin/env bash
# On-demand CN-side diagnostic responder for the relay debug channel. Bounded TTL,
# flock single-instance. Start it when debugging the batch link; it self-exits.
#
#   bash cluster/queue-relay/run_debug_responder.sh                       # 20-min session
#   DEBUG_RESPONDER_TTL=3600 bash cluster/queue-relay/run_debug_responder.sh
set -euo pipefail

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
PY="${PY:-python3}"
LOCK="${DEBUG_RESPONDER_LOCK:-/tmp/relay_debug_responder.lock}"

if [[ ! -f "$RELAY_DIR/.relay.env" ]]; then
  echo "[debug-responder] .relay.env not found at $RELAY_DIR/.relay.env" >&2; exit 2
fi
# Single source of truth: RELAY_URL + RELAY_TOKEN + RELAY_SERVER_ID + the corp
# proxy (http_proxy/https_proxy) all live in .relay.env.
source "$RELAY_DIR/.relay.env"
[[ -n "${https_proxy:-}" ]] && export https_proxy

if [[ -z "${RELAY_URL:-}" || -z "${RELAY_TOKEN:-}" ]]; then
  echo "[debug-responder] RELAY_URL/RELAY_TOKEN unset (source .relay.env)" >&2; exit 2
fi

export PYTHONPATH="$SANDBOX_DIR:$RELAY_DIR${PYTHONPATH:+:$PYTHONPATH}"
export RELAY_URL RELAY_TOKEN
export RELAY_SERVER_ID="${RELAY_SERVER_ID:-}"
export RELAY_ENV_PATH="$RELAY_DIR/.relay.env"
export DEBUG_RESPONDER_TTL="${DEBUG_RESPONDER_TTL:-1200}"

# -n: if a responder already holds the lock, exit immediately (single instance)
exec flock -n "$LOCK" "$PY" "$SANDBOX_DIR/relay_debug_responder.py"
