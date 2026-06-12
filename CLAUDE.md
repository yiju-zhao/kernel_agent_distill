# CLAUDE.md

This file provides guidance to Claude Code when working in this workspace.

## What this workspace is

`/home/yubaifeng/e84381970` on a **DGX Spark GB10** (aarch64, sm_121, **121.7 GB *unified* CPU+GPU memory**) — yubaifeng's hub node. Two ongoing efforts live here:

1. **DrKernel RL transfer** — the 8B CUDA-kernel RL stack migrated from the H100 server (the original H100 workspace doc is archived at `archive/CLAUDE.md.z84318463-h100-orig`; paths in it do NOT apply here).
2. **Dynamic-distillation Stage-0** — Opus-as-teacher experiments (`distill/`). Headline result: GEAK loop + conv template + xhigh effort = **4/4 conv strict-pass (correct + pure-Triton), 3 of 4 faster than cuDNN**. Read `distill/progress/2026-06-03.md` and `2026-06-04.md` before touching anything there.

Restructured 2026-06-04 into the self-contained repo drkernel-lab/ — see MIGRATION.md for old-path translation.

## Layout

| Path | What it is |
|---|---|
| `sandbox/` | Container of **three sibling KernelGYM variants** (restructured 2026-06-12; matrix in `sandbox/README.md`): `gpu-kernelgym/` (CUDA/Triton, :10908 — `bash sandbox/gpu-kernelgym/start_gpu_newstd.sh`), `npu-kernelgym/` (Ascend/CANN, China verifier; added 2026-06-08), `npu-kernelgym-torchtriton/` (Ascend, relaxed torch-default gate; added 2026-06-11). Per-tree scaffold duplication is intentional — each ships whole to its target machine. Cross-site verdict contract: `docs/distributed-inference-verification.md`. |
| ~~`sandbox/drkernel/`~~ | Removed 2026-06-11 (was a 12M vendored RL-training copy nothing imported). A superset lives in the PARKED workspace archive (`archive/drkernel-paper/KernelGYM-upstream-sync-ncu/drkernel/`); also recoverable from git history (≤ `094ce5c`). |
| `data/` | NPU problem sources: `drkernel_python_conv_not_pass/` (139 KernelBench-style conv refs the China side couldn't pass; input to `distill/geak/make_npu_problems.py`) + original `.zip` carrier. |
| `distill/` | Dynamic-distillation Stage-0. Sub-layout (restructured 2026-06-10, see `distill/README.md`): `geak/` harness · `problems/` (`problems_*.jsonl`) · **`results/` (the evidence)** · `progress/` logs · `logs/` (run logs) · `legacy/` (superseded probes) · `tools/` (monitors) · `report/`, `baseline_8b/`. Entry points `serve_opus.py`, `opus_client.py` stay at top. |
| `serving/` | `claude-code-server.py` (OpenAI-compatible Opus proxy, :8001) + `qwen/` vLLM serving |
| `rl-baseline/` | 8B RL launchers, `python_compat/`, legacy-sandbox pin+patches+bootstrap |
| `setup/` | INSTALL + per-arch requirements |
| `cluster/` | multi-node (DGX Spark) interconnect runbook |
| `tools/` | misc analysis tools |
| `docs/` | proposal, specs, plans, notes |
| `envs/drkernel310/` (workspace, outside this repo) | The Python 3.10 env **everything** runs from (aarch64-native rebuild). Also provides `redis-server` / `redis-cli` (NOT on PATH). |
|  `archive/drkernel-paper/models/` (workspace, PARKED) | drkernel-8b-coldstart weights (31G); see workspace archive/drkernel-paper/README.md to resume the 8B line. |
|  `archive/drkernel-paper/KernelGYM-upstream-sync-ncu/` (workspace, PARKED 2026-06-04) | LEGACY :10907 KernelGYM — public clone @ ffd55e9; repo carries pin+patches in `rl-baseline/`. |
|  `archive/drkernel-paper/third_party/` (workspace, PARKED) | H100-transfer data carrier (8B training parquet), NOT a sandbox. |
| `run/` | (workspace) service state: Redis cwd + dump.rdb |

## Python env — read before running anything

No `conda activate`. Use the absolute interpreter: `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10` (call it `$PY`). `CONDA_PREFIX` may point elsewhere — trust the interpreter path.

## Services & ports

| Port | Service | Start | Notes |
|---|---|---|---|
| 6379 | Redis | `envs/drkernel310/bin/redis-server --port 6379 --daemonize yes` | Required by :10908. Stores eval payloads+verdicts as hashes `kernelgym_newstd:{task,result}:<task_id>` (fields `data` / `result`) — **lost kernels are recoverable from here** (`envs/drkernel310/bin/redis-cli`). |
| 10908 | New-standard sandbox | `bash sandbox/gpu-kernelgym/start_gpu_newstd.sh` | `/health` works, but its `uptime`/`total_processed` counters are unimplemented (always 0) — check the worker process + `sandbox/gpu-kernelgym/logs/kernelgym_gpu_newstd/api.log` (live) instead; `worker_gpu_0.log` can be stale. |
| 10907 | Legacy KernelGYM | recipe in `GB10_NOTES.md` | Often stopped. Don't kill if up without asking. |
| 8001 | serve_opus (Opus proxy) | `cd /tmp/opus_server_scratch && env -u CLAUDE_EFFORT OPUS_EFFORT=<level> OPUS_HOST=127.0.0.1 OPUS_PORT=8001 setsid nohup $PY .../serve_opus.py >> .../serve_opus.log 2>&1 & disown` | Effort is read at **launch** — changing it requires a restart. Always `-u CLAUDE_EFFORT` (the session exports xhigh). |
| 8000 | `qwen` docker (vLLM) | `docker start qwen` | **Mutually exclusive with experiments**: it pins ~95 GB of the 121 GB unified memory → global OOM (SIGKILLs everything, no traceback). `sg docker -c "docker stop qwen"` before any eval/Opus run. |

Health: `curl http://127.0.0.1:10908/health` · eval scoreboard: query Redis result hashes.

## Speedup semantics (so numbers aren't misread)

`speedup = reference_runtime / kernel_runtime`, both = **mean of 100 CUDA-event-timed trials** (3 warmups, same randomized inputs), **clipped at 3.0**. The reference is the original torch (cuDNN) model, **re-measured fresh per submission** (`use_reference_cache` defaults off and our eval client sends no `uuid`). "strict-pass" = `correctness AND NOT decoy_kernel` (pure-Triton AST gate); speedup does not affect pass/fail. GB10 caveat: `torch.profiler` per-kernel attribution is flaky on sm_121, but the CUDA-event speedup numbers are sound. The torch "cap 12.0 vs sm_121" warning is harmless.

## Things that will bite you (all earned the hard way)

1. **Stale-code trap (bit us twice):** editing a `.py` does NOTHING to already-running processes. After editing `serve_opus`/`claude-code-server.py`/`run_set.py`, **restart the process** and verify (e.g. `/proc/<pid>/environ`, behavior). When debugging, always check whether the live process predates the fix (`ps -o lstart` vs file mtime).
2. **`pgrep -f` self-matches** the calling shell. Use `ps -eo pid,args | grep '<pattern>' | grep -v grep`.
3. **Compound `kill`/`pkill` + `setsid` in one Bash call trips a sandbox exit-144 guard.** Issue a bare `kill <pid>` first, launch in a separate command. Foreground `sleep` is also blocked (exit 144).
4. **"Done" = transcript file exists.** `run_set.py`-style resumability skips on transcript existence; failed problems never persist → they re-run from scratch on every restart. Empty `transcripts/` after hours ⇒ nothing ever finished, not "nothing ran".
5. **`apt` is broken** (expired NVIDIA workbench key). Install standalone binaries instead of `apt install`.
6. **Effort levels are a real experimental variable**: medium ≈ fast but fails hard fused conv chains (retreats to torch); xhigh ≈ ~2 h/problem but escapes that trap. xhigh's old "timeout death" was a harness bug (fixed: output salvage + `hard_cap=3600` + `retries=0`), not the effort itself.
7. **Opus stream shows `think 0c` + long silent stretches** during deep thinking — pings keep the connection alive; it's not a hang. Judge liveness by the driver process + log mtime.
8. **Three KernelGYM trees exist** — see MIGRATION.md table before touching any of them.

## Common commands

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
EXP=/home/yubaifeng/e84381970/drkernel-lab/distill

# GEAK run status snapshot
cd $EXP && $PY geak/show.py

# Launch a GEAK problem-set run (detached, resumable)
OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus setsid nohup $PY $EXP/geak/run_set.py \
  --problems $EXP/problems/problems_conv_probe.jsonl --limit 4 --out-dir results/<name> \
  >> $EXP/logs/<name>.log 2>&1 & disown

# Recover a kernel/verdict from Redis by task id
envs/drkernel310/bin/redis-cli -p 6379 hget 'kernelgym_newstd:result:<task_id>' result
envs/drkernel310/bin/redis-cli -p 6379 hget 'kernelgym_newstd:task:<task_id>_kernel' data

# 8B training-curve plot (legacy)
$PY tools/watch_critic_score_mean.py <log_path>
```

## Cross-machine context

- H100 server access + 8B RL baseline numbers: see memory `drkernel-rl-transfer` and `distill/baseline_8b/`.
- Cross-site NPU verification loop (GB10 ↔ China verifier via VPS relay): `cluster/queue-relay/` + `docs/distributed-inference-verification.md`. (The old spark2/spark3 interconnect setup docs were removed as obsolete in `4ecb12b`, 2026-06-10.)
- Progress-log convention: `distill/progress/YYYY-MM-DD.md` — append, don't rewrite history; corrections get their own dated section.
