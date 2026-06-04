#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${DRKERNEL_ROOT:-/home/yubaifeng/e84381970}"
BASELINE_DIR="${ROOT_DIR}/baseline/KernelGYM-upstream-sync-ncu"
ENV_DIR="${ROOT_DIR}/envs/drkernel310"
COMPAT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/python_compat"

MODEL_PATH="${ROOT_DIR}/models/hkust-nlp/drkernel-8b-coldstart"
TRAIN_DATASET="${ROOT_DIR}/third_party/KernelGYM/drkernel/data/hkust-nlp/cuda_llm_rl_thinking_1025.parquet"
VALID_DATASET="${ROOT_DIR}/third_party/KernelGYM/drkernel/data/hkust-nlp/validation_data_thinking.parquet"
CHECKPOINT_ROOT="${ROOT_DIR}/checkpoints/drkernel_baseline_ncu"

SERVER_URL="http://127.0.0.1:10907"
REDIS_PORT="6379"
API_PORT="10907"
METRICS_PORT="10908"  

KERNELGYM_LOG_DIR="${BASELINE_DIR}/logs/kernelgym_gpu0123_ncu"
TRAIN_LOG_DIR="${ROOT_DIR}/logs/drkernel_baseline_ncu_rl"
TMP_DIR="${ROOT_DIR}/tmp"

mkdir -p "${KERNELGYM_LOG_DIR}" "${TRAIN_LOG_DIR}" "${CHECKPOINT_ROOT}" "${TMP_DIR}"

TRAIN_EXTRA_ARGS=("$@")
: "${SKIP_TRAIN:=0}"
: "${TRAIN_FOREGROUND:=0}"

KERNELGYM_BOOT_LOG="${KERNELGYM_LOG_DIR}/boot_$(date -u +%Y%m%dT%H%M%SZ).log"
TRAIN_LOG="${TRAIN_LOG_DIR}/drkernel_8b_rl_$(date -u +%Y%m%dT%H%M%SZ).log"

export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONNOUSERSITE=1
# GB10 (sm_121a): triton's bundled ptxas is CUDA 12.8 and only knows up to
# sm_120a, so it fatals on this GPU. Use the system CUDA-13 ptxas instead.
export TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas"
# vLLM 0.11.2 is a CUDA-12 build; provide libcudart.so.12 (cu130 torch ships only .so.13).
export LD_LIBRARY_PATH="${ENV_DIR}/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"

kill_pid_group() {
  local pid="${1:-}"
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi

  kill -TERM "-${pid}" 2>/dev/null || true
  kill -TERM "${pid}" 2>/dev/null || true
  sleep 2

  if kill -0 "${pid}" 2>/dev/null; then
    kill -KILL "-${pid}" 2>/dev/null || true
    kill -KILL "${pid}" 2>/dev/null || true
  fi
}

kill_process_group() {
  local pgid="${1:-}"
  if [[ -z "${pgid}" ]]; then
    return 0
  fi

  kill -TERM "-${pgid}" 2>/dev/null || true
  sleep 2
  kill -KILL "-${pgid}" 2>/dev/null || true
}

collect_training_pgids() {
  ps -eo pgid=,cmd= | awk '
    /(^| )bash \.\/run_8b_rl_from_8bsft_baseline\.sh/ ||
    /(^| )python -m kernel\.main_kernel/ ||
    /^ *[0-9]+ +ray::TaskRunner\.run$/ ||
    /^ *[0-9]+ +ray::MultiTurnAsyncvLLMEngine\.generate_sequences$/ ||
    /^ *[0-9]+ +ray::WorkerDict($| )/ ||
    /^ *[0-9]+ +ray::DistributedRewardCache$/ ||
    /^ *[0-9]+ +ray::SlowestRequestTracker$/ ||
    /^ *[0-9]+ +ray::TokenBucketWorker$/ ||
    /^ *[0-9]+ +ray::_HybridHttpWorker\.submit_and_poll$/ {
      print $1
    }
  ' | sort -u
}

stop_existing_training() {
  local train_pid_file="${TMP_DIR}/drkernel_8b_rl_baseline_ncu.pid"

  if [[ -f "${train_pid_file}" ]]; then
    kill_pid_group "$(cat "${train_pid_file}" 2>/dev/null || true)"
    rm -f "${train_pid_file}"
  fi

  mapfile -t training_pgids < <(collect_training_pgids)
  for pgid in "${training_pgids[@]}"; do
    kill_process_group "${pgid}"
  done

  pkill -f "[r]un_8b_rl_from_8bsft_baseline.sh" 2>/dev/null || true
  pkill -f "[p]ython -m kernel.main_kernel" 2>/dev/null || true
  pkill -f "ray::TaskRunner.run" 2>/dev/null || true
  pkill -f "ray::MultiTurnAsyncvLLMEngine.generate_sequences" 2>/dev/null || true
  pkill -f "ray::WorkerDict" 2>/dev/null || true
  pkill -f "ray::DistributedRewardCache" 2>/dev/null || true
  pkill -f "ray::SlowestRequestTracker" 2>/dev/null || true
  pkill -f "ray::TokenBucketWorker" 2>/dev/null || true
  pkill -f "ray::_HybridHttpWorker.submit_and_poll" 2>/dev/null || true
  sleep 2
}

stop_existing_kernelgym() {
  local kernelgym_pid_file="${TMP_DIR}/kernelgym_baseline_ncu_launcher.pid"

  if [[ -f "${kernelgym_pid_file}" ]]; then
    kill_pid_group "$(cat "${kernelgym_pid_file}" 2>/dev/null || true)"
    rm -f "${kernelgym_pid_file}"
  fi

  pkill -f "[k]ernelgym.server.api.server" 2>/dev/null || true
  pkill -f "[k]ernelgym.worker.worker_monitor" 2>/dev/null || true
  pkill -f "[k]ernelgym.worker.single_worker" 2>/dev/null || true
  pkill -f "[k]ernelgym.worker.gpu_worker" 2>/dev/null || true
  pkill -f "[s]tart_all_with_monitor.sh" 2>/dev/null || true
  pkill -f "uvicorn.*[k]ernelgym" 2>/dev/null || true

  if command -v lsof >/dev/null 2>&1; then
    lsof -tiTCP:"${API_PORT}" -sTCP:LISTEN 2>/dev/null | xargs -r kill -TERM 2>/dev/null || true
    sleep 2
    lsof -tiTCP:"${API_PORT}" -sTCP:LISTEN 2>/dev/null | xargs -r kill -KILL 2>/dev/null || true
  fi

  sleep 2

  if command -v redis-cli >/dev/null 2>&1; then
    redis-cli -h localhost -p "${REDIS_PORT}" --scan --pattern "kernelgym:*" \
      | xargs -r redis-cli -h localhost -p "${REDIS_PORT}" DEL >/dev/null 2>&1 || true
  fi
}

write_baseline_env() {
  cat > "${BASELINE_DIR}/.env" <<EOF
# Baseline KernelGYM local config
API_HOST=127.0.0.1
API_PORT=${API_PORT}
API_WORKERS=4
API_RELOAD=false

GPU_DEVICES=[0,1,2,3]
GPU_MEMORY_LIMIT=16GB
NODE_ID=baseline-gpu-0-1-2-3

REDIS_HOST=localhost
REDIS_PORT=${REDIS_PORT}
REDIS_DB=0
REDIS_PASSWORD=
REDIS_KEY_PREFIX=kernelgym

WORKER_POOL_SIZE=1
MAX_TASKS_PER_WORKER=100

# NCU: enabled via env var (exported below before start_all_with_monitor.sh),
# NOT here, because pydantic Settings rejects unknown keys in the .env file.
# _maybe_run_ncu_profile reads os.environ["KERNELGYM_ENABLE_NCU"] directly.

DEFAULT_TOOLKIT=kernelbench
DEFAULT_BACKEND_ADAPTER=kernelbench
DEFAULT_BACKEND=triton

LOG_LEVEL=INFO
LOG_DIR=logs/kernelgym_gpu0123_ncu
ENABLE_METRICS=true
ENABLE_PROFILING=true
VERBOSE_ERROR_TRACEBACK=true
SAVE_EVAL_RESULTS=false
EVAL_RESULTS_PATH=logs/eval_results.jsonl
EOF
}

wait_for_health() {
  local timeout_s="${1:-120}"
  local start_ts
  start_ts="$(date +%s)"

  while true; do
    if curl -fsS "${SERVER_URL}/health" >/dev/null 2>&1; then
      return 0
    fi

    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      echo "KernelGYM health check timed out after ${timeout_s}s" >&2
      return 1
    fi

    sleep 2
  done
}

echo "[0/3] Stopping existing RL processes..."
stop_existing_training

echo "[1/3] Stopping existing KernelGYM processes..."
stop_existing_kernelgym

echo "[2/3] Starting baseline KernelGYM on physical GPUs 1,2,3..."
write_baseline_env
(
  cd "${BASELINE_DIR}"
  export PYTHONPATH="${COMPAT_DIR}:${BASELINE_DIR}:${BASELINE_DIR}/drkernel:${BASELINE_DIR}/drkernel/verl:${PYTHONPATH:-}"
  export DRKERNEL_VLLM12_COMPAT="1"
  export CUDA_VISIBLE_DEVICES="0,1,2,3"
  export LOG_DIR="logs/kernelgym_gpu0123_ncu"
  # Turn on NCU at the env-var level so the KGym worker subprocesses inherit it
  # (the .env file is for pydantic settings; _maybe_run_ncu_profile reads os.environ).
  export KERNELGYM_ENABLE_NCU="1"
  setsid nohup bash ./start_all_with_monitor.sh \
    > "${KERNELGYM_BOOT_LOG}" 2>&1 < /dev/null &
  echo $! > "${TMP_DIR}/kernelgym_baseline_ncu_launcher.pid"
)

wait_for_health 120

if [[ "${SKIP_TRAIN}" == "1" ]]; then
  echo "[3/3] SKIP_TRAIN=1, leaving KernelGYM running without starting RL."
  echo "KernelGYM URL: ${SERVER_URL}"
  echo "KernelGYM boot log: ${KERNELGYM_BOOT_LOG}"
  echo "KernelGYM launcher pid file: ${TMP_DIR}/kernelgym_baseline_ncu_launcher.pid"
  exit 0
fi

echo "[3/3] Starting 8B RL on physical GPUs 4,5,6,7..."
if [[ "${TRAIN_FOREGROUND}" == "1" ]]; then
  cd "${ROOT_DIR}/baseline"
  export PYTHONPATH="${COMPAT_DIR}:${BASELINE_DIR}:${BASELINE_DIR}/drkernel:${BASELINE_DIR}/drkernel/verl:${PYTHONPATH:-}"
  export DRKERNEL_VLLM12_COMPAT="1"
  export CUDA_VISIBLE_DEVICES="4,5,6,7"
  export WANDB_MODE="offline"
  export TOKENIZERS_PARALLELISM="false"
  export KERNELGYM_SERVER_URL="${SERVER_URL}"
  export HDFS_CHECKPOINT_PATH="${CHECKPOINT_ROOT}"
  export ARNOLD_WORKER_NUM="1"
  export ARNOLD_WORKER_GPU="4"
  echo "KernelGYM URL: ${SERVER_URL}"
  echo "KernelGYM boot log: ${KERNELGYM_BOOT_LOG}"
  echo "Training log: ${TRAIN_LOG}"
  exec bash ./run_8b_rl_from_8bsft_baseline_ncu.sh \
    "${TRAIN_DATASET}" \
    "${VALID_DATASET}" \
    "${TRAIN_EXTRA_ARGS[@]}"
fi

(
  cd "${ROOT_DIR}/baseline"
  export PYTHONPATH="${COMPAT_DIR}:${BASELINE_DIR}:${BASELINE_DIR}/drkernel:${BASELINE_DIR}/drkernel/verl:${PYTHONPATH:-}"
  export DRKERNEL_VLLM12_COMPAT="1"
  export CUDA_VISIBLE_DEVICES="4,5,6,7"
  export WANDB_MODE="offline"
  export TOKENIZERS_PARALLELISM="false"
  export KERNELGYM_SERVER_URL="${SERVER_URL}"
  export HDFS_CHECKPOINT_PATH="${CHECKPOINT_ROOT}"
  export ARNOLD_WORKER_NUM="1"
  export ARNOLD_WORKER_GPU="4"
  setsid nohup bash ./run_8b_rl_from_8bsft_baseline_ncu.sh \
    "${TRAIN_DATASET}" \
    "${VALID_DATASET}" \
    "${TRAIN_EXTRA_ARGS[@]}" \
    > "${TRAIN_LOG}" 2>&1 < /dev/null &
  echo $! > "${TMP_DIR}/drkernel_8b_rl_baseline_ncu.pid"
)

echo "KernelGYM URL: ${SERVER_URL}"
echo "KernelGYM boot log: ${KERNELGYM_BOOT_LOG}"
echo "Training log: ${TRAIN_LOG}"
echo "KernelGYM launcher pid file: ${TMP_DIR}/kernelgym_baseline_ncu_launcher.pid"
echo "Training pid file: ${TMP_DIR}/drkernel_8b_rl_baseline_ncu.pid"
