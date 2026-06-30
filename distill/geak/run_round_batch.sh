#!/usr/bin/env bash
# GB10 launcher for the round-based batch pipeline. Detached + resumable
# (SQLite track.db + per-problem state files persist; re-running continues).
#
#   RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<tok> \
#     bash distill/geak/run_round_batch.sh problems/problems_npu.jsonl results/npu_batch_r1 8
set -euo pipefail
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
EXP=/home/yubaifeng/e84381970/drkernel-lab/distill
PROBLEMS="${1:?usage: run_round_batch.sh PROBLEMS OUT_DIR [LIMIT] [MAX_ROUNDS]}"
OUT_DIR="${2:?missing OUT_DIR}"
LIMIT="${3:-0}"
MAX_ROUNDS="${4:-5}"

: "${RELAY_URL:?set RELAY_URL=https://47.76.103.20}"
: "${RELAY_TOKEN:?set RELAY_TOKEN=<relay token>}"

mkdir -p "$EXP/$OUT_DIR" "$EXP/logs"
LOG="$EXP/logs/$(basename "$OUT_DIR").log"
echo "[run-round-batch] problems=$PROBLEMS out=$OUT_DIR limit=$LIMIT max_rounds=$MAX_ROUNDS log=$LOG"
echo "[run-round-batch] host_id=${RELAY_HOST_ID:-<single-host>}"
echo "[run-round-batch] server_id=${RELAY_SERVER_ID:-<single-server>}"
setsid nohup "$PY" "$EXP/geak/run_round_batch.py" \
  --problems "$EXP/$PROBLEMS" --out-dir "$EXP/$OUT_DIR" \
  --limit "$LIMIT" --max-rounds "$MAX_ROUNDS" >> "$LOG" 2>&1 &
disown
echo "[run-round-batch] launched pid=$! ; tail -f $LOG"
