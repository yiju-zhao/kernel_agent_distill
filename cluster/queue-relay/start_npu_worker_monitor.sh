#!/usr/bin/env bash
set -euo pipefail

# Start the China-side NPU worker monitor with a pid file and log file.
# Run from anywhere; the script always uses the .relay.env beside relay_client.py.

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${NPU_WORKER_LOG_DIR:-$RELAY_DIR/logs}"
PID_FILE="${NPU_WORKER_PID_FILE:-$LOG_DIR/npu_worker_monitor.pid}"
LOG_FILE="${NPU_WORKER_LOG_FILE:-$LOG_DIR/npu_worker_monitor.log}"
mkdir -p "$LOG_DIR"

is_worker_pid() {
  local pid="$1"
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  ps -p "$pid" -o args= 2>/dev/null | grep -Eq 'npu_verify_worker.py|run_npu_worker.sh'
}

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if is_worker_pid "$pid"; then
    echo "[npu-worker-monitor-start] already running pid=$pid"
    echo "[npu-worker-monitor-start] log=$LOG_FILE"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

existing="$(pgrep -af 'npu_verify_worker.py|run_npu_worker.sh' || true)"
if [[ -n "$existing" && "${NPU_WORKER_ALLOW_DUP:-0}" != "1" ]]; then
  echo "[npu-worker-monitor-start] found existing worker-like process; stop it first:" >&2
  echo "$existing" >&2
  echo "[npu-worker-monitor-start] run: $RELAY_DIR/stop_npu_worker_monitor.sh" >&2
  exit 1
fi

if [[ ! -f "$RELAY_DIR/.relay.env" ]]; then
  echo "[npu-worker-monitor-start] missing relay env: $RELAY_DIR/.relay.env" >&2
  exit 2
fi

{
  echo
  echo "[$(date -Is)] [npu-worker-monitor-start] starting"
  echo "[npu-worker-monitor-start] relay_dir=$RELAY_DIR"
  echo "[npu-worker-monitor-start] log=$LOG_FILE"
} >> "$LOG_FILE"

(
  cd "$RELAY_DIR"
  unset RELAY_ENV_FILE
  unset PYTHONPATH
  export NPU_WORKER_RELAY_ENV_FILE="$RELAY_DIR/.relay.env"
  export RELAY_STREAM="${RELAY_STREAM:-0}"
  export RELAY_DEQUEUE_WAIT="${RELAY_DEQUEUE_WAIT:-5}"
  exec nohup bash "$RELAY_DIR/run_npu_worker.sh"
) >> "$LOG_FILE" 2>&1 &

pid="$!"
echo "$pid" > "$PID_FILE"
sleep 1

if is_worker_pid "$pid"; then
  echo "[npu-worker-monitor-start] started pid=$pid"
  echo "[npu-worker-monitor-start] log=$LOG_FILE"
else
  echo "[npu-worker-monitor-start] worker exited early; tail log:" >&2
  tail -40 "$LOG_FILE" >&2 || true
  rm -f "$PID_FILE"
  exit 1
fi
