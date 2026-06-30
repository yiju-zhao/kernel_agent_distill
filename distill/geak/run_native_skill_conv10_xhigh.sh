#!/usr/bin/env bash
# Launch the Codex /goal native-skill conv10 experiment with the bundled
# AscendOpGenAgent triton-ascend-conv source.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO="${REPO:-$(cd "${EXP}/.." && pwd)}"
PY="${PY:-/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10}"

PROBLEMS="${PROBLEMS:-${EXP}/problems/problems_npu_conv.jsonl}"
LIMIT="${LIMIT:-10}"
SAFETY_MAX_EVALS="${SAFETY_MAX_EVALS:-5}"
PATIENCE="${PATIENCE:-2}"
CONTEXT_LIMIT="${CONTEXT_LIMIT:-4}"
CONTEXT_CHAR_BUDGET="${CONTEXT_CHAR_BUDGET:-2200}"
TAP_TIMEOUT_SECONDS="${TAP_TIMEOUT_SECONDS:-7200}"

OUT_NAME="${OUT_NAME:-native_skill_codex_goal_convskill_conv10_xhigh_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${EXP}/results/${OUT_NAME}}"
LOG="${LOG:-${SCRIPT_DIR}/${OUT_NAME}.log}"
PID_FILE="${PID_FILE:-${OUT_DIR}/pid}"

SOURCE_NAME="${SOURCE_NAME:-ascendopgenagent_triton}"
SOURCE_COMMIT="${SOURCE_COMMIT:-9b4ebd8}"
SOURCE_ROOT="${SOURCE_ROOT:-${SCRIPT_DIR}/external_sources/ascendopgenagent_triton/9b4ebd8/skills/triton}"
SOURCE_URL="${SOURCE_URL:-https://github.com/brucexi999/AscendOpGenAgent/tree/add-triton-ascend-conv-skill/skills/triton/triton-ascend-conv}"

TAP_BIN="${TAP_BIN:-${REPO}/.tools/claude-tap-venv/bin/claude-tap}"
if [[ ! -x "$TAP_BIN" ]]; then
  TAP_BIN="${TAP_BIN_FALLBACK:-claude-tap}"
fi
CODEX_MODEL="${CODEX_MODEL:-gpt-5.5}"
CODEX_REASONING_EFFORT="${CODEX_REASONING_EFFORT:-xhigh}"

HARDWARE_NAME="${HARDWARE_NAME:-Ascend910_9362}"
HARDWARE_GRID_LIMIT="${HARDWARE_GRID_LIMIT:-65535}"
HARDWARE_NOTE="${HARDWARE_NOTE:-Use the triton-ascend-conv implicit-GEMM references for Conv2d/Conv3d, keep each launch grid dimension <= 65535, and reduce block footprint after UB or grid failures.}"

RELAY_URL="${RELAY_URL:-https://47.76.103.20}"
DRY_RUN="${DRY_RUN:-0}"
FOREGROUND="${FOREGROUND:-0}"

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
  echo "[native-conv10] Python not executable: $PY" >&2
  exit 2
fi
if [[ ! -f "$PROBLEMS" ]]; then
  echo "[native-conv10] problems file missing: $PROBLEMS" >&2
  exit 2
fi
if [[ ! -d "$SOURCE_ROOT" ]]; then
  echo "[native-conv10] source root missing: $SOURCE_ROOT" >&2
  exit 2
fi
if [[ "$DRY_RUN" != "1" && -z "${RELAY_TOKEN:-}" ]]; then
  echo "[native-conv10] RELAY_TOKEN is required for the NPU remote relay" >&2
  exit 2
fi

# GB10 reaches the relay directly; proxy env from other sessions would route this wrong.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

mkdir -p "$OUT_DIR" "$(dirname "$LOG")"

cmd=(
  "$PY" -m geak.run_native_skill_goal_pilot
  --problems "$PROBLEMS"
  --limit "$LIMIT"
  --safety-max-evals "$SAFETY_MAX_EVALS"
  --patience "$PATIENCE"
  --context-limit "$CONTEXT_LIMIT"
  --context-char-budget "$CONTEXT_CHAR_BUDGET"
  --out-dir "$OUT_DIR"
  --run-id "$OUT_NAME"
  --external-source-root "$SOURCE_ROOT"
  --source-name "$SOURCE_NAME"
  --source-commit "$SOURCE_COMMIT"
  --source-url "$SOURCE_URL"
  --tap-bin "$TAP_BIN"
  --codex-model "$CODEX_MODEL"
  --codex-reasoning-effort "$CODEX_REASONING_EFFORT"
  --tap-timeout-seconds "$TAP_TIMEOUT_SECONDS"
  --hardware-name "$HARDWARE_NAME"
  --hardware-grid-limit "$HARDWARE_GRID_LIMIT"
  --hardware-note "$HARDWARE_NOTE"
)

cat <<EOF
[native-conv10] configured run
  problems       $PROBLEMS
  limit          $LIMIT
  out_dir        $OUT_DIR
  log            $LOG
  source_root    $SOURCE_ROOT
  source_commit  $SOURCE_COMMIT
  relay_url      $RELAY_URL
EOF

if [[ "$DRY_RUN" == "1" ]]; then
  printf '[native-conv10] dry-run command:\n  cd %q && ' "$REPO"
  printf 'PYTHONPATH=distill EVAL_BACKEND=npu_remote RELAY_URL=%q RELAY_TOKEN=<hidden> ' "$RELAY_URL"
  printf '%q ' "${cmd[@]}"
  printf '>> %q 2>&1\n' "$LOG"
  exit 0
fi

if [[ "$FOREGROUND" == "1" ]]; then
  echo "$$" > "$PID_FILE"
  cd "$REPO"
  export PYTHONPATH=distill EVAL_BACKEND=npu_remote RELAY_URL RELAY_TOKEN
  exec "${cmd[@]}" >> "$LOG" 2>&1
fi

(
  cd "$REPO"
  export PYTHONPATH=distill EVAL_BACKEND=npu_remote RELAY_URL RELAY_TOKEN
  setsid nohup "${cmd[@]}" >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
)

RUN_PID="$(cat "$PID_FILE")"
echo "[native-conv10] run pid=$RUN_PID"
echo "[native-conv10] monitor: tail -f $LOG"
echo "[native-conv10] outputs: $OUT_DIR"
