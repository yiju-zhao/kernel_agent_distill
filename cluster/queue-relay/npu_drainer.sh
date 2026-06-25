#!/usr/bin/env bash
# Consolidated CN-side batch-drainer control — one script, subcommands.
#
#   npu_drainer.sh once         # run a single drain now (this is what cron invokes)
#   npu_drainer.sh start [MIN]  # install/refresh a */MIN cron that runs `once` (default 5)
#   npu_drainer.sh stop         # remove the cron + release any in-flight drain
#   npu_drainer.sh status       # cron installed? + last drain + relay /stats
#   npu_drainer.sh monitor      # tail -f the drainer log
#
# The drainer reads code_ctrl on the relay; if a batch is waiting it drains it,
# verifies every task on the local NPU sandbox, pushes results + a result_ctrl
# manifest, and exits. `flock -n` prevents overlapping cron runs.
set -euo pipefail

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
PY="${PY:-python3}"
LOCK="${NPU_DRAINER_LOCK:-/tmp/npu_drainer.lock}"
LOG="${NPU_DRAINER_LOG:-$HOME/eason/drainer.log}"
SELF="$RELAY_DIR/npu_drainer.sh"
CRON_TAG="# npu_drainer"          # marker so start/stop/status can find our line idempotently

# Source the corporate proxy (https_proxy) + the relay env (RELAY_URL/RELAY_TOKEN),
# and export what npu_batch_drainer.py needs. Exits 2 if .relay.env is missing.
_source_env() {
  local login="${NPU_LOGIN_ENV:-$HOME/w84449419/npu_login_env.sh}"
  [[ -f "$login" ]] && source "$login"          # best-effort; proxy path varies per site
  [[ -n "${https_proxy:-}" ]] && export https_proxy
  if [[ ! -f "$RELAY_DIR/.relay.env" ]]; then
    echo "[npu_drainer] .relay.env not found at $RELAY_DIR/.relay.env" >&2
    exit 2
  fi
  source "$RELAY_DIR/.relay.env"                 # RELAY_URL + RELAY_TOKEN
  if [[ -z "${RELAY_URL:-}" || -z "${RELAY_TOKEN:-}" ]]; then
    echo "[npu_drainer] RELAY_URL/RELAY_TOKEN unset (check .relay.env)" >&2
    exit 2
  fi
  export PYTHONPATH="$SANDBOX_DIR:$RELAY_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export RELAY_URL RELAY_TOKEN
}

cmd_once() {
  _source_env
  # -n: exit at once if another drain holds the lock (don't queue cron runs)
  exec flock -n "$LOCK" "$PY" "$SANDBOX_DIR/npu_batch_drainer.py"
}

cmd_start() {
  local min="${1:-5}"
  mkdir -p "$(dirname "$LOG")"
  local line="*/$min * * * * PY=$PY $SELF once >> $LOG 2>&1 $CRON_TAG"
  # idempotent: drop any prior npu_drainer line, then add the new one
  { crontab -l 2>/dev/null | grep -vF "$CRON_TAG" || true; echo "$line"; } | crontab -
  echo "[npu_drainer] cron installed (every ${min}m):"
  crontab -l 2>/dev/null | grep -F "$CRON_TAG" || true
}

cmd_stop() {
  { crontab -l 2>/dev/null | grep -vF "$CRON_TAG" || true; } | crontab - || true
  echo "[npu_drainer] cron removed."
  # release an in-flight drain if one is holding the lock
  if command -v fuser >/dev/null 2>&1 && fuser "$LOCK" >/dev/null 2>&1; then
    fuser -k "$LOCK" 2>/dev/null && echo "[npu_drainer] killed in-flight drain holding $LOCK"
  fi
}

cmd_status() {
  echo "== cron =="
  crontab -l 2>/dev/null | grep -F "$CRON_TAG" || echo "(no npu_drainer cron installed)"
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
  start)         shift; cmd_start "${1:-5}" ;;
  stop)          cmd_stop ;;
  status)        cmd_status ;;
  monitor|logs)  cmd_monitor ;;
  *) echo "usage: npu_drainer.sh {once | start [MIN] | stop | status | monitor}" >&2; exit 2 ;;
esac
