#!/usr/bin/env bash
# Launch the Claude-server Opus native-skill conv10 experiment.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO="${REPO:-$(cd "${EXP}/.." && pwd)}"
PY="${PY:-/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10}"

PROBLEMS="${PROBLEMS:-${EXP}/problems/problems_npu_conv.jsonl}"
LIMIT="${LIMIT:-10}"
MAX_ITERS="${MAX_ITERS:-5}"
CONTEXT_LIMIT="${CONTEXT_LIMIT:-4}"
CONTEXT_CHAR_BUDGET="${CONTEXT_CHAR_BUDGET:-2200}"
SKIP_DONE="${SKIP_DONE:-0}"

OUT_NAME="${OUT_NAME:-native_skill_opus_convskill_conv10_xhigh_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${EXP}/results/${OUT_NAME}}"
LOG="${LOG:-${SCRIPT_DIR}/${OUT_NAME}.log}"
PID_FILE="${PID_FILE:-${OUT_DIR}/pid}"

SOURCE_NAME="${SOURCE_NAME:-ascendopgenagent_triton}"
SOURCE_COMMIT="${SOURCE_COMMIT:-9b4ebd8}"
SOURCE_ROOT="${SOURCE_ROOT:-${SCRIPT_DIR}/external_sources/ascendopgenagent_triton/9b4ebd8/skills/triton}"
SOURCE_URL="${SOURCE_URL:-https://github.com/brucexi999/AscendOpGenAgent/tree/add-triton-ascend-conv-skill/skills/triton/triton-ascend-conv}"

OPUS_HOST="${OPUS_HOST:-127.0.0.1}"
OPUS_PORT="${OPUS_PORT:-8001}"
OPUS_URL="${OPUS_URL:-http://${OPUS_HOST}:${OPUS_PORT}}"
OPUS_MODEL="${OPUS_MODEL:-opus}"
OPUS_EFFORT="${OPUS_EFFORT:-xhigh}"
OPUS_SCRATCH="${OPUS_SCRATCH:-/tmp/opus_server_scratch}"
RESTART_OPUS="${RESTART_OPUS:-0}"

HARDWARE_NAME="${HARDWARE_NAME:-Ascend910_9362}"
HARDWARE_GRID_LIMIT="${HARDWARE_GRID_LIMIT:-65535}"
HARDWARE_NOTE="${HARDWARE_NOTE:-Use the triton-ascend-conv implicit-GEMM references for Conv2d/Conv3d, keep each launch grid dimension <= 65535, and reduce block footprint after UB or grid failures.}"

RELAY_URL="${RELAY_URL:-https://47.76.103.20}"

if [[ -f "${REPO}/.relay.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  . "${REPO}/.relay.env"
  set +a
fi
if [[ -f "${REPO}/cluster/queue-relay/.relay.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  . "${REPO}/cluster/queue-relay/.relay.env"
  set +a
fi

if [[ ! -x "$PY" ]]; then
  echo "[native-opus-conv10] Python not executable: $PY" >&2
  exit 2
fi
if [[ ! -f "$PROBLEMS" ]]; then
  echo "[native-opus-conv10] problems file missing: $PROBLEMS" >&2
  exit 2
fi
if [[ ! -d "$SOURCE_ROOT" ]]; then
  echo "[native-opus-conv10] source root missing: $SOURCE_ROOT" >&2
  exit 2
fi
if [[ -z "${RELAY_TOKEN:-}" ]]; then
  echo "[native-opus-conv10] RELAY_TOKEN is required for the NPU remote relay" >&2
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
  echo "[native-opus-conv10] started serve_opus pid=$(cat "$OPUS_SCRATCH/serve_opus.pid") effort=$OPUS_EFFORT port=$OPUS_PORT"
}

mapfile -t OPUS_PIDS < <(find_opus_pids)
if (( ${#OPUS_PIDS[@]} > 0 )); then
  if [[ "$RESTART_OPUS" == "1" ]]; then
    echo "[native-opus-conv10] restarting existing serve_opus pids: ${OPUS_PIDS[*]}"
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
      echo "[native-opus-conv10] serve_opus is already running, but not confirmed as OPUS_EFFORT=${OPUS_EFFORT} on port ${OPUS_PORT}." >&2
      echo "[native-opus-conv10] Re-run with RESTART_OPUS=1 to restart it, or restart serve_opus manually." >&2
      echo "[native-opus-conv10] Existing pids: ${OPUS_PIDS[*]}" >&2
      exit 3
    fi
    echo "[native-opus-conv10] reusing serve_opus pids: ${OPUS_PIDS[*]} effort=$OPUS_EFFORT port=$OPUS_PORT"
  fi
else
  start_opus
fi

mkdir -p "$OUT_DIR" "$(dirname "$LOG")"

cmd=(
  "$PY" -m geak.run_native_skill_opus_pilot
  --problems "$PROBLEMS"
  --limit "$LIMIT"
  --max-iters "$MAX_ITERS"
  --context-limit "$CONTEXT_LIMIT"
  --context-char-budget "$CONTEXT_CHAR_BUDGET"
  --out-dir "$OUT_DIR"
  --run-id "$OUT_NAME"
  --external-source-root "$SOURCE_ROOT"
  --source-name "$SOURCE_NAME"
  --source-commit "$SOURCE_COMMIT"
  --source-url "$SOURCE_URL"
  --opus-url "$OPUS_URL"
  --opus-model "$OPUS_MODEL"
  --hardware-name "$HARDWARE_NAME"
  --hardware-grid-limit "$HARDWARE_GRID_LIMIT"
  --hardware-note "$HARDWARE_NOTE"
)
if [[ "$SKIP_DONE" == "1" ]]; then
  cmd+=(--skip-done)
fi

cat <<EOF
[native-opus-conv10] configured run
  problems       $PROBLEMS
  limit          $LIMIT
  max_iters      $MAX_ITERS
  out_dir        $OUT_DIR
  log            $LOG
  source_root    $SOURCE_ROOT
  source_commit  $SOURCE_COMMIT
  opus_url       $OPUS_URL
  opus_model     $OPUS_MODEL
  opus_effort    $OPUS_EFFORT
  relay_url      $RELAY_URL
EOF

(
  cd "$REPO"
  export PYTHONPATH=distill EVAL_BACKEND=npu_remote OPUS_URL OPUS_MODEL RELAY_URL RELAY_TOKEN
  export LOCAL_PRECHECK="${LOCAL_PRECHECK:-0}"
  export FORCE_VECTOR_CONV="${FORCE_VECTOR_CONV:-0}"
  setsid nohup "${cmd[@]}" >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
)

RUN_PID="$(cat "$PID_FILE")"
echo "[native-opus-conv10] run pid=$RUN_PID"
echo "[native-opus-conv10] monitor: tail -f $LOG"
echo "[native-opus-conv10] outputs: $OUT_DIR"
