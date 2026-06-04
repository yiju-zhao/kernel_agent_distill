# NCU integration in the sync RL pipeline

Implementation map of how Nsight Compute (NCU) profiling was added to the
production sync RL stack. The fork lives at
`baseline/KernelGYM-upstream-sync-ncu/` — a clone of `KernelGYM-upstream` with
NCU wired in. Two cooperating processes (KernelGYM evaluator + VERL trainer)
are joined by one extra field, `enable_ncu`, threaded end-to-end.

Launched via `baseline/launch_drkernel_8b_rl_baseline_ncu.sh` →
`baseline/run_8b_rl_from_8bsft_baseline_ncu.sh`.

## Why NCU runs only on turn 0

NCU adds ~2–5 s per kernel and locks GPU clocks (which would distort the
timed perf pass that drives Fast@p). To keep eval latency bounded and
speedup measurement clean:

1. NCU runs **after** the timed perf step, never replacing it.
2. NCU runs only on **turn 0** of multi-turn rollouts. Turn 0 is when the
   model first produces a kernel; the resulting NCU summary is fed back
   into the turn-1 prompt. Turns 2+ skip NCU entirely.
3. NCU runs only on **correct** kewhernels — profiling a broken kernel is
   meaningless.

Three gates enforce this (any False stops the run):

- Explicit `enable_ncu=False` from the trainer per-call.
- Env var `KERNELGYM_ENABLE_NCU=1` (global on/off).
- `kernel_exec_result.correctness == True`.

## KernelGYM side — runs `ncu` and attaches a summary

| File | Change |
|---|---|
| `kernelgym/toolkit/kernelbench/ncu_profile.py` | **New.** Builds a self-contained runner script (kernel + reference source base64-embedded, imported as modules to dodge pickling `ModelNew`), invokes `sudo -n /usr/local/cuda/bin/ncu --csv --section SpeedOfLight --metrics ...` against `envs/drkernel310/bin/python`, parses CSV → `{kernel_id: {name, metrics}}`. `build_ncu_summary()` renders top-5 kernels with roofline label, SM/DRAM/TensorCore %, occupancy, regs/thread, smem, L1/L2 hit, and a rule-based `_hint()` (e.g. "no tensor-core activity — consider tl.dot"). 120 s subprocess timeout. |
| `kernelgym/toolkit/kernelbench/pipeline.py` | New `_maybe_run_ncu_profile(...)` (line 333). Applies the three gates above. On success writes `metadata.ncu_summary`, `metadata.ncu_overhead_sec`, `metadata.ncu_num_kernels`. Wired into `eval_kernel_against_ref` **after** the perf step (line 621). |
| `kernelgym/toolkit/kernelbench/toolkit.py` | Passes `enable_ncu=task.enable_ncu` through to the pipeline (two call sites). |
| `kernelgym/workflow/kernelbench_helpers.py` | Same: forwards `task.enable_ncu`. |
| `kernelgym/schema/task.py` | Adds `enable_ncu: Optional[bool] = None` to both task dataclasses. |
| `kernelgym/server/api/models.py` | Adds `enable_ncu` to the HTTP request model. `None` → fall back to env var; `True/False` overrides per-call. |

### Why source-string input (not callable + pickle)

Pickling dynamically-defined classes like `ModelNew` fails on the receiving
side; the runner process can't import the original module. The runner
script writes the source to a temp file and imports it under a known name
inside the child process.

### Metric set (single SpeedOfLight pass)

```
sm__throughput.avg.pct_of_peak_sustained_elapsed
dram__throughput.avg.pct_of_peak_sustained_elapsed
smsp__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active
sm__warps_active.avg.pct_of_peak_sustained_active
launch__registers_per_thread
launch__shared_mem_per_block_static
l1tex__t_sector_hit_rate.pct
lts__t_sector_hit_rate.pct
gpu__time_duration.sum
```

### Roofline label rules (`_roofline_label`)

| SM% | DRAM% | Label |
|---|---|---|
| ≥ 60 | — | compute-bound |
| < 60 | ≥ 60 | memory-bound — well-utilized |
| < 30 | < 30 | latency-bound or under-utilized |
| else | else | memory-bound — under-utilized |

### Hint rules (`_hint`)

| Condition | Hint |
|---|---|
| `tc < 1%` and `sm < 50%` | "no tensor-core activity — consider tl.dot for matmul-shaped reductions" |
| `occ < 30%` and `regs ≥ 64` | "low occupancy likely register-bound — reduce per-thread registers or BLOCK size" |
| `dram < 30%` and `sm < 30%` | "kernel under-utilized — increase work per program or check coalescing" |
| `dram > 60%` and `sm < 30%` | "bandwidth-saturated — fuse adjacent ops or reduce redundant reads" |
| else | "looks balanced; further gains likely need algorithmic changes" |

## Training side — first-turn-only gating

| File | Change |
|---|---|
| `drkernel/kernel/workers/rollout/vllm_rollout/vllm_async_engine.py` | Captures `turn_idx_for_ncu = req.get_num_turns()` and passes via `reward_kwargs` to the reward function (line 1722). `get_num_turns()` is 0-indexed and reflects turns completed **before** this turn, so the turn that just generated the response has index == `get_num_turns()`. |
| `drkernel/kernel/workers/reward_manager/kernel_async.py` | `execute_env` now accepts `turn_idx`; `_process_single_turn` forwards it from kwargs. Passes through to `compute_score` so KGym can gate first-turn-only NCU. |
| `drkernel/kernel/rewards/kernel_reward.py` | Converts: `enable_ncu_flag = (turn_idx == 0)` if known, else `None`. Stamps into the KGym task. Prints `[NCU-GATE] batch_size=... turn_idx=... enable_ncu=...` for greppable trainer logs. |
| `drkernel/kernel/rewards/reward_client.py` | Forwards `enable_ncu` into the HTTP payload only when explicitly `True/False`. `None` is omitted so the server falls back to its env var. |

## Launchers

- **`baseline/launch_drkernel_8b_rl_baseline_ncu.sh`** — clone of the
  baseline launcher with:
  - `BASELINE_DIR` → `KernelGYM-upstream-sync-ncu`
  - Checkpoint root → `checkpoints/drkernel_baseline_ncu`
  - Train log dir → `logs/drkernel_baseline_ncu_rl`
  - KernelGYM GPU layout shifted to **0,1,2,3** (vs `2,3` in baseline) for
    NCU headroom; `NODE_ID=baseline-gpu-0-1-2-3`
  - **`export KERNELGYM_ENABLE_NCU="1"`** before
    `start_all_with_monitor.sh`. The comment in the script notes that
    pydantic `Settings` rejects unknown keys in `.env`, so this must be a
    real env var — `_maybe_run_ncu_profile` reads `os.environ` directly.
  - PID files renamed to `*_ncu.pid`.
- **`baseline/run_8b_rl_from_8bsft_baseline_ncu.sh`** — identical to the
  baseline run script except `BASELINE_DIR` points at the sync-ncu tree.

## Data flow

```
vllm_async_engine (knows turn index)
  → kernel_async reward manager (forwards turn_idx)
    → kernel_reward.compute_score (enable_ncu_flag = turn_idx == 0)
      → reward_client (HTTP POST with enable_ncu field)
        → KernelGYM API models.py (accepts field)
          → schema/task.py (task object carries enable_ncu)
            → toolkit.py / kernelbench_helpers.py (forwards)
              → pipeline.eval_kernel_against_ref
                → _maybe_run_ncu_profile (gates + invokes)
                  → ncu_profile.profile_and_summarize_source
                    → metadata.ncu_summary returned in HTTP response
                      → next-turn prompt rendering picks it up
```

## GPU layout for the NCU run

| GPUs | Use |
|---|---|
| 0,1,2,3 | KernelGYM workers (4 workers, expanded from baseline's 2,3) |
| 4,5,6,7 | RL training (FSDP + async vLLM rollout) |

The expansion to 4 KGym GPUs absorbs the NCU wallclock overhead so it
doesn't bottleneck rollout.

## Where NCU output is stored on disk

Two log surfaces depending on what you want:

### Validation trajectories — clean, structured, full conversations

```
baseline/KernelGYM-upstream-sync-ncu/drkernel/wandb/
  offline-run-20260517_204435-2em7qpjd/files/media/table/val/generations_<step>_*.table.json
  offline-run-20260521_041318-2em7qpjd/files/media/table/val/generations_<step>_*.table.json
```

- 18 val steps × up to 10 samples = ~163 NCU-bearing trajectories total.
- Each row has `input_N` + `output_N` + `score_N` columns. `input_N` is
  the rendered turn-2 user prompt with the NCU summary embedded inside
  an `Env Result: {...}` JSON block; `output_N` is the model's reply.
- Val set is deterministic → 163 raw blocks collapse to **32 unique
  content hashes**.
- This is the source for all EX1–EX10 examples below.

### Training trajectories — every NCU call, in the giant RL log

```
logs/drkernel_baseline_ncu_rl/
  drkernel_8b_rl_20260517T204149Z.log   1.8 GB   19,391 ncu_summary blobs
  drkernel_8b_rl_20260521T041032Z.log   995 MB   15,413 ncu_summary blobs
  drkernel_8b_rl_20260517T203847Z.log    80 KB   (early restart, ignore)
```

~34,800 NCU blobs total — effectively every NCU pass that ran during
training. The reward manager prints the entire `Env Result` dict for
every rollout, so each entry carries the NCU summary alongside
`speedup`, `num_custom_kernel`, `num_total_kernels`, per-aten-op CUDA
timing breakdown, rollout `task_id`, and timestamp. Each entry is one
log line; newlines inside the summary are escaped as `\n`.

Useful grep patterns:

```bash
# Every NCU summary (multi-KB lines)
grep "ncu_summary" logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_20260521T041032Z.log

# Gating decisions (23,475 total across both logs)
grep "NCU-GATE" logs/drkernel_baseline_ncu_rl/*.log

# Full Env Result lines (ncu_summary + reward + speedup + per-kernel times)
grep "Env Result:" logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_20260521T041032Z.log
```

### Where NCU output is NOT stored

- `baseline/KernelGYM-upstream-sync-ncu/kernelgym/logs/kernelgym_gpu0123_ncu/*.log`
  — KGym worker/API logs, **0 occurrences**. The
  `print(f"[Eval] Running NCU profile ...")` calls in `pipeline.py` are
  gated by `verbose=True`, not set in production.
- `baseline/KernelGYM-upstream-sync-ncu/drkernel/outputs/2026-05-*/main_kernel.log`
  — Hydra-managed Python logs; don't capture Ray worker stdout where
  `Env Result` prints land.
- `claw_agent_rollouts/` — claw-container only, unrelated to sync NCU.

### Practical tip

If you want **paired trajectories** (turn-0 kernel + NCU summary +
turn-2 model reply), the val wandb JSON is the easy path — already
structured per (problem, sample, step). Reconstructing that from the
training log requires correlating `task_id`s across multiple `Env
Result` lines plus the generation log lines, which is doable but messy
because the giant log interleaves Ray actors.

## Real examples from the sync-ncu training run

All extracted from the val wandb tables listed above (JSON parse →
`data[row][col]` for `input_*` columns → regex `"ncu_summary": "..."`).

### Distributions (across all 815 individual kernel entries in 163 summaries)

**Roofline labels:**

| Count | Label |
|---|---|
| 443 | compute-bound |
| 209 | memory-bound — under-utilized |
| 88 | memory-bound — well-utilized |
| 75 | latency-bound or under-utilized |

**Hint emissions (semicolon-split):**

| Count | Hint |
|---|---|
| 368 | "low occupancy likely register-bound — reduce per-thread registers or BLOCK size" |
| 303 | "no tensor-core activity — consider tl.dot for matmul-shaped reductions" |
| 226 | "looks balanced; further gains likely need algorithmic changes" |
| 75 | "kernel under-utilized — increase work per program or check coalescing" |
| 63 | "bandwidth-saturated — fuse adjacent ops or reduce redundant reads" |

**Trainer gating** (from `[NCU-GATE]` markers in
`logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_20260521T041032Z.log`):

| Count | Decision |
|---|---|
| 7,121 | `turn_idx=0 enable_ncu=True` |
| 8,409 | `turn_idx=1 enable_ncu=False` |
| 7,945 | `turn_idx=2 enable_ncu=False` |

### EX1 — pure compute-bound, low occupancy (step 150, output_3)

`_gn_normalize_affine_kernel` is the dominant cost — 30 ms each, 49% of
profiled time, register-bound at 24% occupancy.

```
[1] _gn_normalize_affine_kernel
    Time: 30382.91 us (49% of profiled)
    Roofline: compute-bound (70% of SM peak)
    SM 70% | DRAM 1% | TensorCores 0.1%
    Occupancy 24% | regs/thread 112 | smem 0 B | L1 hit 5% | L2 hit 99%
    Hint: low occupancy likely register-bound — reduce per-thread
          registers or BLOCK size

[3] sm80_xmma_fprop_implicit_gemm_f32f32_..._tilesize128x32x8_stage3_warp...
    Time: 764.80 us (1% of profiled)
    Roofline: compute-bound (82% of SM peak)
    SM 82% | DRAM 10% | TensorCores 0.0%
    Occupancy 19% | regs/thread 166 | smem 0 B | L1 hit 78% | L2 hit 91%
    Hint: low occupancy likely register-bound — reduce per-thread
          registers or BLOCK size
```

### EX2 — bandwidth-saturated + mixed profile (step 110, output_6)

cuBLAS FFMA GEMM at 87% SM is the heavy hitter; small `row_sum_dim1_kernel`
triggers the bandwidth-saturated hint at 68% DRAM, 8% SM.

```
[1] sm80_xmma_gemm_f32f32_..._tilesize128x128x8_stage3_warpsize2x2x1_ffma_aligna4_...
    Time: 3324.51 us (50% of profiled)
    Roofline: compute-bound (87% of SM peak)
    SM 87% | DRAM 3% | TensorCores 0.0%
    Occupancy 12% | regs/thread 254 | smem 0 B | L1 hit 3% | L2 hit 90%
    Hint: low occupancy likely register-bound — reduce per-thread
          registers or BLOCK size

[3] row_sum_dim1_kernel
    Time: 15.55 us (0% of profiled)
    Roofline: memory-bound — well-utilized (68% of DRAM peak)
    SM 8% | DRAM 68% | TensorCores 0.2%
    Occupancy 45% | regs/thread 32 | smem 0 B | L1 hit 0% | L2 hit 3%
    Hint: no tensor-core activity — consider tl.dot for matmul-shaped
          reductions; bandwidth-saturated — fuse adjacent ops or reduce
          redundant reads
```

### EX3 — latency-bound under-utilized BatchNorm (step 100, output_4)

The canonical "bad custom kernel" example. One-program-per-channel design,
Python for-loops inside the kernel:

```
[1] bn_reduce_kernel
    Time: 6699.07 us (43% of profiled)
    Roofline: latency-bound or under-utilized (2% DRAM, 4% SM)
    SM 4% | DRAM 2% | TensorCores 0.1%
    Occupancy 6% | regs/thread 28 | smem 0 B | L1 hit 11% | L2 hit 2%
    Hint: no tensor-core activity — consider tl.dot for matmul-shaped
          reductions; kernel under-utilized — increase work per program
          or check coalescing
```

The model's turn-2 response to this profile (verbatim from
`ncu_trajectory_example.txt`):

> "The main potential optimization target is our Triton BatchNorm
> statistics kernel. The profiler shows it's latency/underutilized
> (SM ~4%, DRAM ~2%, reg/thread 28), which suggests limited occupancy
> and compute-heavy scalar loops inside each program. … Increase the
> number of concurrent programs (C \* tiles_N \* tiles_HW), improving
> occupancy."

### EX4 — memory-bound well-utilized epilogue (step 0, output_9)

cuBLAS conv at 60% SM with the highest tensor-core activity seen in the
dataset (20.3% TC); custom `_epilogue_min_add_scale_kernel` reaches 90%
DRAM peak.

```
[1] sm80_xmma_fprop_implicit_gemm_tf32f32_..._tilesize128x128x16_stage4_...
    Time: 1925.06 us (30% of profiled)
    Roofline: compute-bound (60% of SM peak)
    SM 60% | DRAM 24% | TensorCores 20.3%
    Occupancy 12% | regs/thread 234 | smem 0 B | L1 hit 3% | L2 hit 94%
    Hint: low occupancy likely register-bound — reduce per-thread
          registers or BLOCK size

[5] _epilogue_min_add_scale_kernel
    Time: 681.34 us (11% of profiled)
    Roofline: memory-bound — well-utilized (90% of DRAM peak)
    SM 54% | DRAM 90% | TensorCores 0.7%
    Occupancy 88% | regs/thread 32 | smem 0 B | L1 hit 11% | L2 hit 52%
    Hint: looks balanced; further gains likely need algorithmic changes
```

### EX5 — Custom Triton matmul that should use tl.dot but doesn't (step 0, output_2)

Hand-rolled matmul-bias-swish fusion. 255 regs/thread, 12% occupancy,
TC 0.5% — the hint pretty much names the obvious fix.

```
[1] matmul_bias_swish_kernel
    Time: 4433.25 us (37% of profiled)
    Roofline: memory-bound — under-utilized (32% of DRAM peak)
    SM 16% | DRAM 32% | TensorCores 0.5%
    Occupancy 12% | regs/thread 255 | smem 0 B | L1 hit 65% | L2 hit 36%
    Hint: no tensor-core activity — consider tl.dot for matmul-shaped
          reductions; low occupancy likely register-bound — reduce
          per-thread registers or BLOCK size

[3] void at::<unnamed>::RowwiseMomentsCUDAKernel<float>(...)
    Time: 1264.77 us (11% of profiled)
    SM 50% | DRAM 13% | TC 0.4% | Occ 32% | regs 27 | smem 768 B
    Hint: no tensor-core activity — consider tl.dot for matmul-shaped
          reductions
```

### EX6 — cuDNN BatchNorm forward path (step 150, output_4)

After the model abandoned `bn_reduce_kernel` and reverted to cuDNN BN,
the top kernel changed entirely:

```
[1] void cudnn::bn_fw_tr_1C11_kernel_NCHW<...>
    Time: 1255.33 us (27% of profiled)
    Roofline: memory-bound — under-utilized (37% of DRAM peak)
    SM 28% | DRAM 37% | TensorCores 0.0%
    Occupancy 25% | regs/thread 48 | smem 144 B | L1 hit 13% | L2 hit 43%
    Hint: no tensor-core activity — consider tl.dot for matmul-shaped
          reductions
```

### EX7 — Hopper-native sm90 conv backward (step 100, output_7)

Only place the `sm90_xmma_*` code path appears. The dgrad kernel triggers
all three "stackable" hints simultaneously — the only example where 3
hints fire on a single kernel.

```
[1] sm90_xmma_dgrad_implicit_gemm_indexed_f32f32_tf32f32_f32_nhwckrsc_nhwc_
    tilesize256x64x32_w...
    Time: 2544.54 us (32% of profiled)
    Roofline: latency-bound or under-utilized (15% DRAM, 22% SM)
    SM 22% | DRAM 15% | TensorCores 0.4%
    Occupancy 19% | regs/thread 168 | smem 0 B | L1 hit 99% | L2 hit 97%
    Hint: no tensor-core activity — consider tl.dot for matmul-shaped
          reductions; low occupancy likely register-bound — reduce per-
          thread registers or BLOCK size; kernel under-utilized — increase
          work per program or check coalescing

[3] void cudnn::nhwcToNchwKernel<...>
    Time: 948.35 us (12% of profiled)
    SM 71% | DRAM 63% | TC 0.0% | Occ 91% | smem 4224 B
    Hint: looks balanced; further gains likely need algorithmic changes
```

### EX8 — Custom kernel achieving bandwidth-saturated regime (step 100, output_9 variant)

`_clamp_add_bias_scale_kernel` is genuinely well-tuned: 70% DRAM at 81%
occupancy with only 32 regs. The tl.dot hint still fires but is
non-actionable on a pure elementwise op.

```
[1] _clamp_add_bias_scale_kernel
    Time: 5767.58 us (36% of profiled)
    Roofline: memory-bound — well-utilized (70% of DRAM peak)
    SM 9% | DRAM 70% | TensorCores 0.1%
    Occupancy 81% | regs/thread 32 | smem 0 B | L1 hit 3% | L2 hit 48%
    Hint: no tensor-core activity — consider tl.dot for matmul-shaped
          reductions; bandwidth-saturated — fuse adjacent ops or reduce
          redundant reads
```

### EX9 — Tensor-core-active cuBLAS tile (step 140, output_10)

Different tile (`128x64x32`, stage 5). 16% TC but only 6% occupancy:

```
[1] sm80_xmma_fprop_implicit_gemm_tf32f32_..._tilesize128x64x32_stage5_w...
    Time: 1885.66 us (37% of profiled)
    Roofline: memory-bound — under-utilized (12% of DRAM peak)
    SM 48% | DRAM 12% | TensorCores 16.1%
    Occupancy 6% | regs/thread 168 | smem 0 B | L1 hit 0% | L2 hit 95%
    Hint: low occupancy likely register-bound — reduce per-thread
          registers or BLOCK size
```

### EX10 — Two custom Triton kernels dominate (step 130, output_6)

`linear_matmul_bias_kernel` at 167 regs but only 23% SM is the textbook
"rewrote a matmul as a giant scalar loop" case:

```
[1] void at::elementwise_kernel<...>
    Time: 547.39 us (26% of profiled)
    SM 20% | DRAM 29% | TC 0.9% | Occ 89% | regs 18
    Hint: no tensor-core activity — consider tl.dot ...; kernel
          under-utilized — increase work per program ...

[3] linear_matmul_bias_kernel
    Time: 482.82 us (23% of profiled)
    Roofline: latency-bound or under-utilized (2% DRAM, 23% SM)
    SM 23% | DRAM 2% | TensorCores 0.0%
    Occupancy 17% | regs/thread 167 | smem 0 B | L1 hit 15% | L2 hit 98%
    Hint: no tensor-core activity — consider tl.dot ...; low occupancy
          likely register-bound ...; kernel under-utilized — increase
          work per program ...
```

### Observations from the 32 unique summaries

- Same `output_N` column at adjacent steps often shares a summary
  (e.g. `output_9` is identical at steps 0/100/150/160/170 — that
  problem's kernel didn't change). Stepwise change of summary →
  the model changed its kernel.
- Custom Triton kernels appear as hot-path in problems 2, 4, 6, 9 —
  those are the problems where NCU feedback has a chance to influence
  behavior. Problems 1, 7, 8, 10 stay on cuBLAS/cuDNN throughout.
- `regs/thread = 254/255` (compiler register spill cap) appears
  constantly on cuBLAS GEMM kernels and is one of the dominant signals
  the model sees.
- Largest single-kernel time observed: **30.4 ms**
  (`_gn_normalize_affine_kernel`, step 150). Smallest top-5 entry:
  **7.26 µs** (`void at::reduce_kernel<...>`, step 110).
- No "pure latency-bound" summary exists — every val sample's top-5
  contains at least one compute- or memory-bound launch.
- TC activity peaks at 20.3% (cuBLAS TF32 conv); almost everything else
  is <1%, which is why the `tl.dot` hint fires 303× across the dataset.

## Operational notes

- `KERNELGYM_ENABLE_NCU=1` is the global kill-switch. To turn NCU off
  without re-launching, unset it on the KernelGYM side and restart the
  workers — the trainer's `enable_ncu` flag is "no opinion / fall back to
  env var" semantics when the var is absent.
- `[NCU-GATE]` log lines in trainer stdout confirm gating decisions per
  batch.
- KGym log dirs for this fork: `logs/kernelgym_gpu0123_ncu/`.
- Training log dir: `logs/drkernel_baseline_ncu_rl/`.
- The NCU pass is best-effort: timeout/crash → empty summary, training
  continues. Errors land in `metadata.ncu_error`.

## Transferring to another server

Goal: stand up the same NCU RL training stack on a second machine so that
`bash baseline/launch_drkernel_8b_rl_baseline_ncu.sh` runs end-to-end with
no further edits. Targeting the **`ncu`** branch on
`https://github.com/brucexi999/KernelGYM.git` (first-turn-only NCU at
commit `ffd55e9`, plus `README_NCU.md`).

Layout assumption: the new server uses the same root path
`/home/ubuntu/z84318463`. If the user or root differs, you must edit
`ROOT_DIR` at the top of `baseline/launch_drkernel_8b_rl_baseline_ncu.sh`
and `baseline/run_8b_rl_from_8bsft_baseline_ncu.sh` (those paths are
hard-coded, not derived).

### 0. Source-server snapshot of what we'll move

| Item | Size | Where it lives now |
|---|---|---|
| Code (sync-ncu fork) | ~50 MB | `baseline/KernelGYM-upstream-sync-ncu/` — pushed to `brucexi999/KernelGYM` branch `ncu` |
| Launcher + run script + compat shim | ~17 KB | `baseline/launch_drkernel_8b_rl_baseline_ncu.sh`, `baseline/run_8b_rl_from_8bsft_baseline_ncu.sh`, `baseline/python_compat/sitecustomize.py` — **NOT in any git repo** |
| Python env | 12 GB | `envs/drkernel310/` |
| SFT model (drkernel-8b-coldstart) | 31 GB | `models/hkust-nlp/drkernel-8b-coldstart/` |
| Train + val parquets | ~400 MB | `third_party/KernelGYM/drkernel/data/hkust-nlp/` |
| KernelGYM `.env` | <1 KB | `baseline/KernelGYM-upstream-sync-ncu/.env` |
| Workspace docs / aux | <100 KB | `notes_ncu_sync.md`, `CLAUDE.md`, `scripts/monitor_ncu_per_turn_prompts.py`, `watch_critic_score_mean.py` |

Excluded (regenerated or not used by sync-NCU): `checkpoints/`, `logs/`,
`tmp/`, `claw_agent_rollouts/`, `wandb/`, sibling repos (`KernelGYM-Claw`,
`slime`, `verl*`, `cann-recipes-train`, `ScaleBox`), `claw-agent-runtime`
docker image.

### 1. System prerequisites on the new server

Install before anything else; nothing below works without these.

| Item | Required version | Notes |
|---|---|---|
| NVIDIA driver | ≥ 570.x | Source has `570.211.01` |
| CUDA | 12.9 at `/usr/local/cuda` | `nvcc --version` shows `cuda_12.9.r12.9` here |
| Nsight Compute | `2025.2.1.x` at `/usr/local/cuda/bin/ncu` | Bundled with CUDA 12.9 |
| GPUs | 4+ training GPUs + 4 KGym GPUs (8 total) | If fewer, edit `GPU_DEVICES` in `.env` and `trainer.n_gpus_per_node` in the run script |
| Docker | running daemon | KGym auto-starts the `kernelgym-redis:7-alpine` container |
| Passwordless sudo for ncu | `/etc/sudoers.d/ncu_profile` containing:<br>`ubuntu ALL=(root) NOPASSWD: /usr/local/cuda/bin/ncu` | **Load-bearing** — `ncu_profile.py` calls `sudo -n /usr/local/cuda/bin/ncu`. Without this every profile call silently fails and `metadata.ncu_error` fills up |

Sanity-check the sudo entry on the new host before copying anything else:

```bash
sudo -n /usr/local/cuda/bin/ncu --version    # must print the version, no prompt
```

### 2. Create the directory layout

```bash
ssh newhost 'mkdir -p \
  ~/z84318463/baseline/python_compat \
  ~/z84318463/envs \
  ~/z84318463/models/hkust-nlp \
  ~/z84318463/third_party/KernelGYM/drkernel/data/hkust-nlp \
  ~/z84318463/scripts \
  ~/z84318463/tmp \
  ~/z84318463/logs/drkernel_baseline_ncu_rl \
  ~/z84318463/checkpoints/drkernel_baseline_ncu'
```

### 3. Install the passwordless ncu sudoers entry

```bash
ssh newhost 'echo "$USER ALL=(root) NOPASSWD: /usr/local/cuda/bin/ncu" | \
  sudo tee /etc/sudoers.d/ncu_profile && sudo chmod 0440 /etc/sudoers.d/ncu_profile'
```

### 4. Clone the code (ncu branch)

```bash
ssh newhost 'git clone -b ncu https://github.com/brucexi999/KernelGYM.git \
  ~/z84318463/baseline/KernelGYM-upstream-sync-ncu'
```

This gives HEAD `ffd55e9` (`docs: add README_NCU.md explaining
first-turn-only NCU integration`) — the documented first-turn-only NCU
implementation. The launcher in step 5 references this exact directory
name; do not rename.

### 5. Copy the workspace-level scripts (not on GitHub)

These four files are what makes the launcher work and are unmanaged by
git. From the source server:

```bash
DST=newhost:/home/ubuntu/z84318463

rsync -av \
  baseline/launch_drkernel_8b_rl_baseline_ncu.sh \
  baseline/run_8b_rl_from_8bsft_baseline_ncu.sh \
  $DST/baseline/

rsync -av baseline/python_compat/sitecustomize.py \
  $DST/baseline/python_compat/

# optional but useful: notes, aux tools
rsync -av notes_ncu_sync.md CLAUDE.md $DST/
rsync -av scripts/monitor_ncu_per_turn_prompts.py $DST/scripts/
rsync -av watch_critic_score_mean.py $DST/
```

`sitecustomize.py` is the `DRKERNEL_VLLM12_COMPAT=1` shim — without it
vLLM's `ExternalRayDistributedExecutor` crashes on the very first
rollout. The launcher sets the env var; the shim is what reads it.

### 6. Copy the Python env (12 GB)

The env is tightly bound to CUDA 12.9 + glibc on the source machine. As
long as the new host matches those, an rsync of the tree is the
reliable path:

```bash
rsync -av --progress envs/drkernel310/ $DST/envs/drkernel310/
```

If the new host has a different glibc / CUDA layout, rebuild instead:

```bash
# on source server, capture the package set
envs/drkernel310/bin/pip freeze > /tmp/drkernel310-requirements.txt
scp /tmp/drkernel310-requirements.txt $DST/

# on new server
python3.10 -m venv ~/z84318463/envs/drkernel310
~/z84318463/envs/drkernel310/bin/pip install --upgrade pip
~/z84318463/envs/drkernel310/bin/pip install -r /home/ubuntu/z84318463/drkernel310-requirements.txt
```

Watch for vLLM and Ray versions — they must match what the
`sitecustomize.py` monkey-patch was written against (the file's own
comments name the API surface it patches).

### 7. Copy the SFT model (31 GB)

```bash
rsync -av --progress models/hkust-nlp/drkernel-8b-coldstart/ \
  $DST/models/hkust-nlp/drkernel-8b-coldstart/
```

Alternative if available on Hugging Face: clone from the hub directly on
the new server. The launcher hard-codes the local path, so the final
directory name must be `models/hkust-nlp/drkernel-8b-coldstart/`.

### 8. Copy the training data (~400 MB)

```bash
rsync -av \
  third_party/KernelGYM/drkernel/data/hkust-nlp/cuda_llm_rl_thinking_1025.parquet \
  third_party/KernelGYM/drkernel/data/hkust-nlp/validation_data_thinking.parquet \
  $DST/third_party/KernelGYM/drkernel/data/hkust-nlp/

# recreate the absolute-path symlinks (used by some scripts as aliases)
ssh newhost 'cd ~/z84318463/third_party/KernelGYM/drkernel/data/hkust-nlp && \
  ln -sf /home/ubuntu/z84318463/third_party/KernelGYM/drkernel/data/hkust-nlp/cuda_llm_rl_thinking_1025.parquet drkernel-rl-data.parquet && \
  ln -sf /home/ubuntu/z84318463/third_party/KernelGYM/drkernel/data/hkust-nlp/validation_data_thinking.parquet drkernel-validation-data.parquet'
```

### 9. Write the KernelGYM `.env`

Either copy this server's `.env`:

```bash
rsync -av baseline/KernelGYM-upstream-sync-ncu/.env \
  $DST/baseline/KernelGYM-upstream-sync-ncu/.env
```

…or regenerate it on the new server:

```bash
cd ~/z84318463/baseline/KernelGYM-upstream-sync-ncu
bash scripts/auto_configure.sh    # writes a default .env
```

…then edit to match this server's settings (the fields that matter for
the NCU run):

```
API_HOST=127.0.0.1
API_PORT=10907
API_WORKERS=4
GPU_DEVICES=[0,1,2,3]
GPU_MEMORY_LIMIT=16GB
NODE_ID=baseline-gpu-0-1-2-3
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_KEY_PREFIX=kernelgym
DEFAULT_TOOLKIT=kernelbench
DEFAULT_BACKEND_ADAPTER=kernelbench
DEFAULT_BACKEND=triton
LOG_DIR=logs/kernelgym_gpu0123_ncu
```

Note: `KERNELGYM_ENABLE_NCU` does **not** go in `.env` — pydantic
`Settings` rejects unknown keys. The launcher exports it as a real
env var before starting the KGym server, and
`_maybe_run_ncu_profile` reads `os.environ` directly.

### 10. Pull the Redis image

```bash
ssh newhost 'docker pull redis:7-alpine'
```

The KGym `start_all_with_monitor.sh` (invoked by the launcher) will run
the `kernelgym-redis` container on first start.

### 11. Launch

```bash
ssh newhost 'bash ~/z84318463/baseline/launch_drkernel_8b_rl_baseline_ncu.sh'
```

The launcher will:

1. Kill any stale Ray / KGym workers.
2. Start KernelGYM on GPUs 0,1,2,3 with `KERNELGYM_ENABLE_NCU=1`.
3. Wait for `curl http://127.0.0.1:10907/health` to come up.
4. Start RL training on GPUs 4,5,6,7 via the run script.

Logs land in:

- KGym boot: `baseline/KernelGYM-upstream-sync-ncu/logs/kernelgym_gpu0123_ncu/boot_*.log`
- Training: `logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log`

Pass-through args still work:

```bash
bash baseline/launch_drkernel_8b_rl_baseline_ncu.sh \
  --save_freq 60 --val_before_train False
```

### 12. Smoke checks (run from the new server)

```bash
# KGym server
curl http://127.0.0.1:10907/health
curl http://127.0.0.1:10907/workers/status

# Trainer process up
ps -ef | grep kernel.main_kernel | grep -v grep

# Live NCU calls in flight
ps -ef | grep '/usr/local/cuda/bin/ncu' | grep -v grep

# Gating decisions stamped by the trainer
grep "NCU-GATE" logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log | head

# First NCU summary in the training log
grep "ncu_summary" logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log | head -1

# Training step progress
python3 watch_critic_score_mean.py logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log
```

### Common failure modes after a fresh transfer

| Symptom | Likely cause |
|---|---|
| Rollout crashes immediately with `ExternalRayDistributedExecutor` AttributeError | `sitecustomize.py` not copied, or `DRKERNEL_VLLM12_COMPAT=1` not exported (the launcher exports it — only happens if you ran the run script directly) |
| Every NCU call fails, `metadata.ncu_error` filled, no `ncu_summary` blobs in log | Sudoers entry missing or wrong username — `sudo -n /usr/local/cuda/bin/ncu --version` will prompt for a password |
| Training hangs before step 1 prints, no obvious error | Stale Ray workers from a prior crash. Re-run the launcher; its `stop_existing_training` phase clears them |
| `No valid samples were selected after filtering` | `reward_model.reference_backend=pytorch` got dropped. The run script sets it; do not strip it |
| KGym `/health` never responds | Redis container failed to start (`docker ps` should show `kernelgym-redis`). On a fresh host, ensure `docker pull redis:7-alpine` succeeded |
| OOM on training start despite same GPU count | Likely a stale Ray plasma store. `pkill ray::` then re-launch |
| Train log shows steps but no `ncu_summary` ever | `KERNELGYM_ENABLE_NCU` not set on the KGym side. Confirm with `ssh newhost 'cat /proc/$(pgrep -f kernelgym.server)/environ | tr "\0" "\n" | grep NCU'` |
