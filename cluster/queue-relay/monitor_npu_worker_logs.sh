#!/usr/bin/env bash
set -euo pipefail

# Follow the NPU worker monitor log. This intentionally does not show setup
# status; use status_npu_worker_monitor.sh for the one-shot status snapshot.

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${NPU_WORKER_LOG_DIR:-$RELAY_DIR/logs}"
LOG_FILE="${NPU_WORKER_LOG_FILE:-$LOG_DIR/npu_worker_monitor.log}"
TAIL_N="${NPU_WORKER_LOG_TAIL:-80}"

mkdir -p "$LOG_DIR"
if [[ ! -f "$LOG_FILE" ]]; then
  echo "[npu-worker-log-monitor] log file missing; creating: $LOG_FILE"
  : > "$LOG_FILE"
fi

echo "[npu-worker-log-monitor] following $LOG_FILE"
echo "[npu-worker-log-monitor] initial_tail=$TAIL_N"
exec tail -n "$TAIL_N" -F "$LOG_FILE"
