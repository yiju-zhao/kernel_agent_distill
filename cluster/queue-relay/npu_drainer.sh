#!/usr/bin/env bash
# Consolidated CN-side batch-drainer control — one script, subcommands.
#
#   npu_drainer.sh once          # run a single drain now
#   npu_drainer.sh start [SEC]   # launch a detached background poll loop (default 60s) — no crontab
#   npu_drainer.sh stop          # stop the loop + release any in-flight drain
#   npu_drainer.sh status        # loop running? + last drain + relay /stats
#   npu_drainer.sh monitor       # tail -f the drainer log
#
# The drainer reads code_ctrl on the relay; if a batch is waiting it drains it,
# verifies every task on the local NPU sandbox, pushes results + a result_ctrl
# manifest, and exits. `start` runs `once` in a flock-guarded loop that survives
# logout (setsid + nohup-style detach) — for sites where crontab is unavailable.
set -euo pipefail

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
PY="${PY:-python3}"
LOCK="${NPU_DRAINER_LOCK:-/tmp/npu_drainer.lock}"
LOG="${NPU_DRAINER_LOG:-$HOME/eason/drainer.log}"
SELF="$RELAY_DIR/npu_drainer.sh"
PIDFILE="${NPU_DRAINER_PIDFILE:-$HOME/eason/npu_drainer.pid}"   # background-loop session-leader pid

# .relay.env is the single source of truth: RELAY_URL + RELAY_TOKEN + (optional)
# RELAY_SERVER_ID + the corp proxy (http_proxy/https_proxy). It is sourced fresh
# every tick, so editing the proxy in .relay.env takes effect on the next drain
# (no restart). Exits 2 if .relay.env is missing or RELAY_URL/RELAY_TOKEN are unset.
_source_env() {
  if [[ ! -f "$RELAY_DIR/.relay.env" ]]; then
    echo "[npu_drainer] .relay.env not found at $RELAY_DIR/.relay.env" >&2
    exit 2
  fi
  source "$RELAY_DIR/.relay.env"
  if [[ -z "${RELAY_URL:-}" || -z "${RELAY_TOKEN:-}" ]]; then
    echo "[npu_drainer] RELAY_URL/RELAY_TOKEN unset (check .relay.env)" >&2
    exit 2
  fi
  [[ -n "${https_proxy:-}" ]] && export https_proxy   # the drainer's HTTPS client reads it from env
  export PYTHONPATH="$SANDBOX_DIR:$RELAY_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export RELAY_URL RELAY_TOKEN
  export RELAY_SERVER_ID="${RELAY_SERVER_ID:-}"   # multi-server routing; npu_batch_drainer main() reads it
}

cmd_once() {
  _source_env
  # -n: exit at once if another drain holds the lock (don't pile up)
  exec flock -n "$LOCK" "$PY" "$SANDBOX_DIR/npu_batch_drainer.py"
}

cmd_start() {
  local interval="${1:-60}"
  mkdir -p "$(dirname "$LOG")" "$(dirname "$PIDFILE")"
  if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
    echo "[npu_drainer] already running (pid $(cat "$PIDFILE")); run 'stop' first"
    return 0
  fi
  # Detached, logout-proof poll loop: each tick runs `once` (which re-sources the
  # proxy + relay env afresh, so a rotated proxy session is picked up), then sleeps.
  setsid bash -c "while true; do \"$SELF\" once || true; sleep $interval; done" \
    >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  disown 2>/dev/null || true
  echo "[npu_drainer] started loop pid=$(cat "$PIDFILE") interval=${interval}s log=$LOG"
}

cmd_stop() {
  if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
    local pid; pid=$(cat "$PIDFILE")
    kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true   # -pid: the whole setsid group
    echo "[npu_drainer] stopped loop pid=$pid"
  else
    echo "[npu_drainer] no running loop (no live pidfile)"
  fi
  rm -f "$PIDFILE"
  # release an in-flight drain still holding the lock
  if command -v fuser >/dev/null 2>&1 && fuser "$LOCK" >/dev/null 2>&1; then
    fuser -k "$LOCK" 2>/dev/null && echo "[npu_drainer] killed in-flight drain holding $LOCK"
  fi
}

cmd_status() {
  echo "== loop =="
  if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
    echo "running (pid $(cat "$PIDFILE"))"
  else
    echo "(not running)"
  fi
  echo "== last drain ($LOG) =="
  tail -n 5 "$LOG" 2>/dev/null || echo "(no log yet)"
  echo "== relay /stats =="
  _source_env
  local proxy=()
  [[ -n "${https_proxy:-}" ]] && proxy=(--proxy "$https_proxy")
  curl -ks -m 8 "${proxy[@]}" -H "Authorization: Bearer $RELAY_TOKEN" "$RELAY_URL/stats" 2>/dev/null \
    && echo || echo "(relay unreachable)"
}

cmd_monitor() {
  mkdir -p "$(dirname "$LOG")"
  exec tail -n 50 -f "$LOG"
}

case "${1:-}" in
  once)          cmd_once ;;
  start)         shift; cmd_start "${1:-60}" ;;
  stop)          cmd_stop ;;
  status)        cmd_status ;;
  monitor|logs)  cmd_monitor ;;
  *) echo "usage: npu_drainer.sh {once | start [SEC] | stop | status | monitor}" >&2; exit 2 ;;
esac
