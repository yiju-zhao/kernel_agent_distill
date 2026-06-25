#!/usr/bin/env bash
# Cron-driven, drain-once-and-exit CN batch verifier. flock prevents overlap if a
# drain runs longer than the cron interval. Safe to call every few minutes.
#
#   */3 * * * *  /home/.../cluster/queue-relay/run_npu_drainer.sh >> ~/eason/drainer.log 2>&1
set -euo pipefail

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
PY="${PY:-python3}"
LOCK="${NPU_DRAINER_LOCK:-/tmp/npu_drainer.lock}"

NPU_LOGIN_ENV="${NPU_LOGIN_ENV:-$HOME/w84449419/npu_login_env.sh}"
[[ -f "$NPU_LOGIN_ENV" ]] && source "$NPU_LOGIN_ENV"   # sets https_proxy (best-effort; proxy path varies)
[[ -n "${https_proxy:-}" ]] && export https_proxy
if [[ ! -f "$RELAY_DIR/.relay.env" ]]; then
  echo "[drainer] .relay.env not found at $RELAY_DIR/.relay.env" >&2; exit 2
fi
source "$RELAY_DIR/.relay.env"   # RELAY_URL + RELAY_TOKEN

if [[ -z "${RELAY_URL:-}" || -z "${RELAY_TOKEN:-}" ]]; then
  echo "[drainer] RELAY_URL/RELAY_TOKEN unset (source .relay.env)" >&2
  exit 2
fi

export PYTHONPATH="$SANDBOX_DIR:$RELAY_DIR${PYTHONPATH:+:$PYTHONPATH}"
export RELAY_URL RELAY_TOKEN
export RELAY_SERVER_ID="${RELAY_SERVER_ID:-}"

# -n: exit immediately if another drain holds the lock (don't queue up cron runs)
exec flock -n "$LOCK" "$PY" "$SANDBOX_DIR/npu_batch_drainer.py"
