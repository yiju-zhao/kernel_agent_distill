#!/usr/bin/env bash
# Single-GPU vLLM OpenAI server for Qwen3.6-27B-FP8 on ONE GB10 node.
# Run this on each node to get two data-parallel replicas (no TP, no Ray).
# Locally it self-re-execs under the docker group if the current shell isn't a member.
# Usage: bash serve_node.sh [PORT]      (default port 8000)
# Env overrides: MODEL_DIR, IMAGE, NAME, MAXLEN, UTIL
set -euo pipefail

# Self-elevate into the docker group if needed (local shell predates the group add).
if ! docker info >/dev/null 2>&1; then
  if getent group docker | grep -qw "$(id -un)"; then
    exec sg docker -c "bash '$(readlink -f "$0")' ${*:-}"
  fi
  echo "ERROR: docker not usable and not in docker group" >&2; exit 1
fi

PORT="${1:-8000}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/qwen3.6-27b-fp8}"
IMAGE="${IMAGE:-vllm/vllm-openai:latest}"
NAME="${NAME:-qwen}"
MAXLEN="${MAXLEN:-32768}"
UTIL="${UTIL:-0.78}"   # local node runs a desktop (~21 GiB used); 0.78*121.7≈95 GiB fits free mem with margin

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --network host --ipc host \
  -e VLLM_HOST_IP=127.0.0.1 -e GLOO_SOCKET_IFNAME=lo \
  -v "$MODEL_DIR":/model:ro \
  --entrypoint vllm \
  "$IMAGE" \
  serve /model \
    --served-model-name qwen3.6-27b \
    --max-model-len "$MAXLEN" \
    --gpu-memory-utilization "$UTIL" \
    --reasoning-parser qwen3 \
    --host 0.0.0.0 --port "$PORT"

echo "started container '$NAME' on :$PORT  (model=$MODEL_DIR image=$IMAGE)"
echo "follow startup: docker logs -f $NAME   (first load takes a few min)"
