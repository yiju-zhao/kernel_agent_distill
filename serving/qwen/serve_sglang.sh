#!/usr/bin/env bash
# Single-GPU SGLang OpenAI server for Qwen3.6-27B-FP8 on one GB10 node.
# Usage: bash serve_sglang.sh [PORT]    (default 8000)
# Env overrides: MODEL_DIR, IMAGE, NAME, CTXLEN, MEMFRAC
set -euo pipefail
if ! docker info >/dev/null 2>&1; then
  if getent group docker | grep -qw "$(id -un)"; then
    exec sg docker -c "bash '$(readlink -f "$0")' ${*:-}"
  fi
  echo "ERROR: docker not usable / not in docker group" >&2; exit 1
fi
PORT="${1:-8000}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/qwen3.6-27b-fp8}"
IMAGE="${IMAGE:-lmsysorg/sglang:latest}"
NAME="${NAME:-qwen-sglang}"
CTXLEN="${CTXLEN:-32768}"
MEMFRAC="${MEMFRAC:-0.85}"
# SPEC selects speculative decoding (all lossless, FP8 preserved):
#   mtp   = NEXTN, the model's native MTP head. BEST all-around: ~1.8x single-stream AND
#           ~89 tok/s concurrent x8 (keeps overlap scheduler). RECOMMENDED default.
#   ngram = n-gram/prompt-lookup. ~2.1x single-stream but cripples concurrency (~16 tok/s x8);
#           only for pure single-user / very repetitive (code-echo) output.
#   off   = plain (no spec) ~8 single / ~58 x8.
SPEC="${SPEC:-mtp}"

SPEC_ARGS=""; SPEC_ENV=""
# hybrid (Gated-DeltaNet) model needs extra_buffer + spec-v2 for any speculative decoding
if [ "$SPEC" = "mtp" ]; then
  SPEC_ENV="-e SGLANG_ENABLE_SPEC_V2=1"
  SPEC_ARGS="--mamba-scheduler-strategy extra_buffer --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
elif [ "$SPEC" = "ngram" ]; then
  SPEC_ENV="-e SGLANG_ENABLE_SPEC_V2=1"
  SPEC_ARGS="--mamba-scheduler-strategy extra_buffer --speculative-algorithm NGRAM --speculative-num-draft-tokens 8 --speculative-num-steps 3"
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --network host --ipc host $SPEC_ENV \
  -v "$MODEL_DIR":/model:ro \
  --entrypoint python3 \
  "$IMAGE" \
  -m sglang.launch_server --model-path /model --served-model-name qwen3.6-27b \
    --host 0.0.0.0 --port "$PORT" --tp 1 \
    --mem-fraction-static "$MEMFRAC" --context-length "$CTXLEN" \
    --reasoning-parser qwen3 $SPEC_ARGS
echo "started SGLang '$NAME' on :$PORT  (model=$MODEL_DIR image=$IMAGE)"
echo "follow startup: docker logs -f $NAME   (first load takes a few min)"
