#!/usr/bin/env bash
set -euo pipefail

# Stop the NPU worker monitor and any leftover monitor/worker process.

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${NPU_WORKER_LOG_DIR:-$RELAY_DIR/logs}"
PID_FILE="${NPU_WORKER_PID_FILE:-$LOG_DIR/npu_worker_monitor.pid}"
WAIT_SECS="${NPU_WORKER_STOP_WAIT:-10}"

pids=()

add_pid() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 0
  for existing in "${pids[@]:-}"; do
    [[ "$existing" == "$pid" ]] && return 0
  done
  pids+=("$pid")
}

if [[ -f "$PID_FILE" ]]; then
  add_pid "$(cat "$PID_FILE" 2>/dev/null || true)"
fi

while read -r pid _cmd; do
  add_pid "$pid"
done < <(pgrep -af 'npu_verify_worker.py|run_npu_worker.sh' || true)

if [[ "${#pids[@]}" -eq 0 ]]; then
  echo "[npu-worker-monitor-stop] no worker process found"
  rm -f "$PID_FILE"
  exit 0
fi

echo "[npu-worker-monitor-stop] stopping pids: ${pids[*]}"
for pid in "${pids[@]}"; do
  kill -TERM "$pid" 2>/dev/null || true
done

deadline=$((SECONDS + WAIT_SECS))
while [[ "$SECONDS" -lt "$deadline" ]]; do
  running=()
  for pid in "${pids[@]}"; do
    kill -0 "$pid" 2>/dev/null && running+=("$pid")
  done
  [[ "${#running[@]}" -eq 0 ]] && break
  sleep 1
done

remaining=()
for pid in "${pids[@]}"; do
  kill -0 "$pid" 2>/dev/null && remaining+=("$pid")
done

if [[ "${#remaining[@]}" -gt 0 ]]; then
  echo "[npu-worker-monitor-stop] force killing pids: ${remaining[*]}"
  for pid in "${remaining[@]}"; do
    kill -KILL "$pid" 2>/dev/null || true
  done
fi

rm -f "$PID_FILE"
echo "[npu-worker-monitor-stop] stopped"
