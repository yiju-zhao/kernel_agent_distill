#!/usr/bin/env bash
set -euo pipefail

# Show worker monitor setup/status only. Use monitor_npu_worker_logs.sh for logs.

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
LOG_DIR="${NPU_WORKER_LOG_DIR:-$RELAY_DIR/logs}"
PID_FILE="${NPU_WORKER_PID_FILE:-$LOG_DIR/npu_worker_monitor.pid}"
LOG_FILE="${NPU_WORKER_LOG_FILE:-$LOG_DIR/npu_worker_monitor.log}"
PENDING_DIR="${NPU_WORKER_PENDING_DIR:-$SANDBOX_DIR/.npu_worker_pending_results}"
PY="${PY:-python3}"

echo "[npu-worker-monitor-status] relay_dir=$RELAY_DIR"
echo "[npu-worker-monitor-status] sandbox_dir=$SANDBOX_DIR"
echo "[npu-worker-monitor-status] log_dir=$LOG_DIR"
echo "[npu-worker-monitor-status] log=$LOG_FILE"
echo "[npu-worker-monitor-status] pid_file=$PID_FILE"
echo "[npu-worker-monitor-status] pending_dir=$PENDING_DIR"
echo "[npu-worker-monitor-status] python=$PY"

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "[npu-worker-monitor-status] pid_file_process:"
    ps -p "$pid" -o pid,ppid,etime,stat,args || true
  else
    echo "[npu-worker-monitor-status] pid_file is stale: ${pid:-empty}"
  fi
else
  echo "[npu-worker-monitor-status] pid_file missing"
fi

echo
echo "[npu-worker-monitor-status] matching worker processes:"
pgrep -af 'npu_verify_worker.py|run_npu_worker.sh' || echo "(none)"

echo
echo "[npu-worker-monitor-status] relay stats:"
if [[ -f "$RELAY_DIR/.relay.env" ]]; then
  (
    cd "$RELAY_DIR"
    # shellcheck disable=SC1091
    source "$RELAY_DIR/.relay.env"
    echo "[npu-worker-monitor-status] relay_stream=${RELAY_STREAM:-unset} dequeue_wait=${RELAY_DEQUEUE_WAIT:-unset} idle_sleep=${RELAY_IDLE_SLEEP:-unset} error_sleep=${RELAY_ERROR_SLEEP:-unset}"
    export PYTHONPATH="$RELAY_DIR"
    "$PY" "$RELAY_DIR/relay_client.py" stats
  ) || echo "[npu-worker-monitor-status] relay stats failed"
else
  echo "[npu-worker-monitor-status] missing $RELAY_DIR/.relay.env"
fi

echo
echo "[npu-worker-monitor-status] pending result files:"
if [[ -d "$PENDING_DIR" ]]; then
  find "$PENDING_DIR" -maxdepth 1 -name '*.json' -printf '%TY-%Tm-%Td %TH:%TM:%TS %s bytes %f\n' | sort || true
else
  echo "(none)"
fi
