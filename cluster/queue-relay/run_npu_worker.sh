#!/usr/bin/env bash
set -euo pipefail

# Run this from cluster/queue-relay on the China verifier host/container.

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
PY="${PY:-python3}"
NPU_SANDBOX_URL="${NPU_SANDBOX_URL:-http://localhost:6999}"

if [[ ! -f "$RELAY_DIR/relay_client.py" ]]; then
  echo "missing relay_client.py in $RELAY_DIR; run from cluster/queue-relay" >&2
  exit 2
fi

if [[ ! -f "$SANDBOX_DIR/npu_verify_worker.py" ]]; then
  echo "missing npu_verify_worker.py in $SANDBOX_DIR; set SANDBOX_DIR if needed" >&2
  exit 2
fi

if [[ ! -f "$RELAY_DIR/.relay.env" ]]; then
  echo "missing relay env: expected $RELAY_DIR/.relay.env" >&2
  exit 2
fi
# shellcheck disable=SC1091
source "$RELAY_DIR/.relay.env"

if [[ -z "${RELAY_URL:-}" || -z "${RELAY_TOKEN:-}" ]]; then
  echo "RELAY_URL and RELAY_TOKEN must be set by the relay env file" >&2
  exit 2
fi

RELAY_STREAM="${RELAY_STREAM:-1}"
RELAY_ENV_FILE="${NPU_WORKER_RELAY_ENV_FILE:-$RELAY_DIR/.relay.env}"

export NPU_SANDBOX_URL
export RELAY_STREAM
export RELAY_ENV_FILE
export PYTHONPATH="$SANDBOX_DIR:$RELAY_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "[run-npu-worker] relay_dir=$RELAY_DIR"
echo "[run-npu-worker] sandbox_dir=$SANDBOX_DIR"
echo "[run-npu-worker] sandbox=$NPU_SANDBOX_URL"
echo "[run-npu-worker] relay=$RELAY_URL"
echo "[run-npu-worker] relay_stream=$RELAY_STREAM"
echo "[run-npu-worker] relay_dequeue_wait=${RELAY_DEQUEUE_WAIT:-25}"
echo "[run-npu-worker] relay_idle_sleep=${RELAY_IDLE_SLEEP:-0}"
echo "[run-npu-worker] relay_error_sleep=${RELAY_ERROR_SLEEP:-5}"
echo "[run-npu-worker] relay_env_file=$RELAY_ENV_FILE"

cd "$SANDBOX_DIR"
exec "$PY" npu_verify_worker.py
