#!/bin/bash
# Start KernelGym GPU-newstd server on :10908 + single worker on cuda:0.
# Uses REDIS_KEY_PREFIX=kernelgym_newstd to avoid collision with live :10907 server.
# Idempotent-ish: safe to run once; check logs if restarting.

set -euo pipefail

CLONE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DRKERNEL_PY:-/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10}"
LOG_DIR="${CLONE}/logs/kernelgym_gpu_newstd"

mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${CLONE}"

# Server settings — port 10908, separate Redis key prefix
export API_HOST=127.0.0.1
export API_PORT=10908
export API_WORKERS=1
export API_RELOAD=false

export REDIS_HOST=localhost
export REDIS_PORT=6379
export REDIS_DB=0
export REDIS_PASSWORD=
export REDIS_KEY_PREFIX=kernelgym_newstd
export REDIS_KEY_PREFIX_LEGACY=kernelgym_newstd

export GPU_DEVICES="[0]"
export LOG_DIR="${LOG_DIR}"
export LOG_LEVEL=INFO
export LOG_TO_FILE=true
export ENABLE_PROFILING=true
export VERBOSE_ERROR_TRACEBACK=true
export WORKER_POOL_SIZE=1
export MAX_TASKS_PER_WORKER=100
export DEFAULT_TOOLKIT=kernelbench
export DEFAULT_BACKEND_ADAPTER=kernelbench
export DEFAULT_BACKEND=triton

echo "Starting KernelGym GPU-newstd API server on :10908 ..."
"${PY}" -m kernelgym.server.api.server \
    > "${LOG_DIR}/api_server.log" 2>&1 &
API_PID=$!
echo "API server PID: ${API_PID}"

echo "Waiting for :10908 to open ..."
for i in $(seq 1 30); do
    if ss -ltn 2>/dev/null | grep -q ':10908'; then
        echo ":10908 is listening."
        break
    fi
    sleep 1
done

if ! ss -ltn 2>/dev/null | grep -q ':10908'; then
    echo "ERROR: :10908 did not open. Check ${LOG_DIR}/api_server.log"
    cat "${LOG_DIR}/api_server.log"
    exit 1
fi

echo "Starting single GPU worker on cuda:0 ..."
"${PY}" -m kernelgym.worker.single_worker \
    --worker-id worker_gpu_newstd_0 \
    --device cuda:0 \
    --persistent \
    > "${LOG_DIR}/worker_gpu_0.log" 2>&1 &
WORKER_PID=$!
echo "Worker PID: ${WORKER_PID}"

echo "KernelGym GPU-newstd started."
echo "Server log: ${LOG_DIR}/api_server.log"
echo "Worker log: ${LOG_DIR}/worker_gpu_0.log"
echo "Health check: curl http://127.0.0.1:10908/health"
