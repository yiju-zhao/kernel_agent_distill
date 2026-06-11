#!/usr/bin/env bash
# Launch a GB10-side NPU-remote GEAK pilot over 10 conv-not-pass problems.
# Defaults: Opus xhigh effort, goal=correct, 3 total feedback rounds.
# For correctness+speed, run with: GOAL=fast MAX_ROUNDS=5 OUT_NAME=npu_conv10_xhigh_fast_r5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO="${REPO:-$(cd "${EXP}/.." && pwd)}"
PY="${PY:-/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10}"

PROBLEMS="${PROBLEMS:-${EXP}/problems/problems_npu_conv.jsonl}"
LIMIT="${LIMIT:-10}"
GOAL="${GOAL:-correct}"
MAX_ROUNDS="${MAX_ROUNDS:-3}"
OUT_NAME="${OUT_NAME:-npu_conv10_xhigh_correct_r3}"
OUT_DIR="${OUT_DIR:-results/${OUT_NAME}}"
LOG="${LOG:-${EXP}/logs/${OUT_NAME}.log}"
PID_FILE="${PID_FILE:-${EXP}/logs/${OUT_NAME}.pid}"

OPUS_HOST="${OPUS_HOST:-127.0.0.1}"
OPUS_PORT="${OPUS_PORT:-8001}"
OPUS_URL="${OPUS_URL:-http://${OPUS_HOST}:${OPUS_PORT}}"
OPUS_MODEL="${OPUS_MODEL:-opus}"
OPUS_EFFORT="${OPUS_EFFORT:-xhigh}"
OPUS_SCRATCH="${OPUS_SCRATCH:-/tmp/opus_server_scratch}"
RESTART_OPUS="${RESTART_OPUS:-0}"

RELAY_URL="${RELAY_URL:-https://47.76.103.20}"
if [[ -z "${RELAY_TOKEN:-}" ]]; then
  echo "[npu-conv10] RELAY_TOKEN is required" >&2
  exit 2
fi

if [[ ! -x "$PY" ]]; then
  echo "[npu-conv10] Python not executable: $PY" >&2
  exit 2
fi
if [[ ! -f "$PROBLEMS" ]]; then
  echo "[npu-conv10] problems file missing: $PROBLEMS" >&2
  exit 2
fi

# GB10 reaches the relay directly; proxy env from other sessions would route this wrong.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

find_opus_pids() {
  ps -eo pid,args | awk -v script="${REPO}/distill/serve_opus.py" '$0 ~ script && $0 !~ /awk/ {print $1}'
}

pid_has_env() {
  local pid="$1" key="$2" value="$3"
  [[ -r "/proc/${pid}/environ" ]] || return 1
  tr '\0' '\n' < "/proc/${pid}/environ" | grep -qx "${key}=${value}"
}

start_opus() {
  mkdir -p "$OPUS_SCRATCH"
  (
    cd "$OPUS_SCRATCH"
    env -u CLAUDE_EFFORT \
      OPUS_EFFORT="$OPUS_EFFORT" \
      OPUS_HOST="$OPUS_HOST" \
      OPUS_PORT="$OPUS_PORT" \
      setsid nohup "$PY" "$REPO/distill/serve_opus.py" \
        >> "$OPUS_SCRATCH/serve_opus.log" 2>&1 &
    echo $! > "$OPUS_SCRATCH/serve_opus.pid"
  )
  sleep 2
  echo "[npu-conv10] started serve_opus pid=$(cat "$OPUS_SCRATCH/serve_opus.pid") effort=$OPUS_EFFORT port=$OPUS_PORT"
}

mapfile -t OPUS_PIDS < <(find_opus_pids)
if (( ${#OPUS_PIDS[@]} > 0 )); then
  if [[ "$RESTART_OPUS" == "1" ]]; then
    echo "[npu-conv10] restarting existing serve_opus pids: ${OPUS_PIDS[*]}"
    for pid in "${OPUS_PIDS[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
    sleep 2
    start_opus
  else
    ok=0
    for pid in "${OPUS_PIDS[@]}"; do
      if pid_has_env "$pid" OPUS_EFFORT "$OPUS_EFFORT" && pid_has_env "$pid" OPUS_PORT "$OPUS_PORT"; then
        ok=1
      fi
    done
    if [[ "$ok" != "1" ]]; then
      echo "[npu-conv10] serve_opus is already running, but not confirmed as OPUS_EFFORT=${OPUS_EFFORT} on port ${OPUS_PORT}." >&2
      echo "[npu-conv10] Re-run with RESTART_OPUS=1 to restart it, or restart serve_opus manually." >&2
      echo "[npu-conv10] Existing pids: ${OPUS_PIDS[*]}" >&2
      exit 3
    fi
    echo "[npu-conv10] reusing serve_opus pids: ${OPUS_PIDS[*]} effort=$OPUS_EFFORT port=$OPUS_PORT"
  fi
else
  start_opus
fi

mkdir -p "$(dirname "$LOG")" "${EXP}/${OUT_DIR}/transcripts"

cat <<EOF
[npu-conv10] launching run_set
  problems     $PROBLEMS
  limit        $LIMIT
  goal         $GOAL
  max_rounds   $MAX_ROUNDS
  out_dir      ${EXP}/${OUT_DIR}
  log          $LOG
  opus_url     $OPUS_URL
  relay_url    $RELAY_URL
EOF

(
  cd "$EXP"
  export OPUS_URL OPUS_MODEL EVAL_BACKEND=npu_remote RELAY_URL RELAY_TOKEN
  setsid nohup "$PY" geak/run_set.py \
    --problems "$PROBLEMS" \
    --limit "$LIMIT" \
    --out-dir "$OUT_DIR" \
    --goal "$GOAL" \
    --max-rounds "$MAX_ROUNDS" \
    >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
)

RUN_PID="$(cat "$PID_FILE")"
echo "[npu-conv10] run_set pid=$RUN_PID"
echo "[npu-conv10] monitor: tail -f $LOG"
echo "[npu-conv10] outputs: ${EXP}/${OUT_DIR}"
