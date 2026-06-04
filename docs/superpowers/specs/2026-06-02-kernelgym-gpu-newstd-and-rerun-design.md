# New KernelGYM Standard — GPU Port + Opus Stage-0 Re-run

**Date:** 2026-06-02
**Status:** Design (decisions approved)
**Owner:** eason
**Depends on / supersedes:** the validity findings in this session (Q1 torch-hybrid acceptance; Q2 speedup-baseline rigor) and `2026-06-02-opus-stage0-analysis-report-design.md` (the report that will be regenerated with honest numbers).

## 1. Goal

Port the **new KernelGYM standard** (shipped as the Ascend/NPU build in `Triton-Training-kernelgym-sandbox.zip`) to **CUDA / the local GB10**, by grafting its evaluation toolkit onto the GB10 KernelGYM. Then **re-run the Opus Stage-0 evaluation** under that standard so the numbers are honest and rigorous. This resolves two defects found this session:

- **Q1 — torch-hybrid acceptance:** the current GB10 KernelGYM only has a runtime decoy hook, so 71/100 of the Opus run's kernels (all conv-family + several Gemm/Matmul) computed an operator via torch (`nn.Conv*`/`nn.Linear`/`@`/`torch.matmul`) yet passed. The new standard's static AST check (`validate_triton_impl.py`, Type1/2/3) rejects exactly these.
- **Q2 — speedup-baseline rigor:** per the Dr.Kernel paper, `fast@p` is speedup over **PyTorch eager**, re-timed on the same hardware, `speedup = min(T_ref/T_kernel, 3)`, correctness over **multiple randomized inputs**. Our run used fixed inputs + unclipped speedup → the 1331× `#80` artifact (an input-specific algebraic short-circuit) which randomized inputs + the clip would kill.

## 2. Key reference facts (grounding)

| Dimension | New standard (NPU sandbox) | Current GB10 KernelGYM | Dr.Kernel paper |
|---|---|---|---|
| Correctness tol | dtype-aware: fp32 `atol=1e-5/rtol≈1.2e-4`, fp16 `1e-3`, bf16 `1e-2`; cast→fp32; multi-output | flat `atol=rtol=1e-2`, no cast | "fixed protocol, multiple randomized inputs" |
| Timing | profiler-based (`torch_npu.profiler`, device self-time, warmup 3 / 100 reps), perf_counter fallback | CUDA-event timer | warmup + repeats; torch profiler for kernel summaries |
| Reward-hacking | runtime hook **+ static AST** (`validate_triton_impl`: Type1 no-kernel / Type2 defined-not-called / Type3 torch-mixed, also flags Python loops & >1 launch) | runtime hook only | — |
| Speedup baseline | `reference_backend` ∈ {`pytorch`(eager), `torch_compile`} | same field | **eager primary**, torch.compile secondary; `min(ratio, 3)` |
| Hardware | (sandbox runs on NPU) | GB10 sm_121 | H100 |

API surface, registry machinery, and `/evaluate` schema are **identical** between the new sandbox and the GB10 KernelGYM (confirmed) — so the probe/client needs no change.

## 3. Architecture — SP1: GPU port (minimal toolkit graft)

**Strategy:** clone the GB10 KernelGYM package to a new location and graft the new standard's CUDA-ified toolkit into it, served on a **fresh port (:10908)** so the live `:10907` server is never mutated.

**Files grafted from the new sandbox into the clone, then CUDA-ified** (under `kernelgym/toolkit/kernelbench/`):

| File | Change |
|---|---|
| `correctness.py` | dtype-aware tolerance table; cast both tensors to fp32 before compare; multi-output; **multiple randomized inputs** (vary seed across the N correctness trials — not a single fixed seed); `.npu`→`.cuda`, `torch.npu.synchronize`→`torch.cuda.synchronize` |
| `profiling.py` | `torch_npu.profiler`→`torch.profiler` with `ProfilerActivity.CUDA`; parse `key_averages()` device self-time (CUDA analogue of the operator CSV); `torch.npu.*`→`torch.cuda.*`; `ASCEND_RT_VISIBLE_DEVICES`→`CUDA_VISIBLE_DEVICES`; perf_counter fallback uses `torch.cuda.synchronize` |
| `timing.py` | `torch.npu.Event`→`torch.cuda.Event`, device queries → cuda |
| `pipeline.py` | `torch.npu`→`torch.cuda` throughout; tensor `.npu(device=)`→`.cuda(device=)`; verify the `fillKernelExecResult` call ordering (the NPU version has a possibly-unreachable branch at lines ~103–114) so the AST check actually runs on every eval |
| `triton_detect.py` | CUDA hooks (`is_cuda`); **fix the `has_npu`/`has_cuda` variable bug**; keep CuPy/Numba detection |
| `validate_triton_impl.py` | device-agnostic AST check — port as-is; this is the compliance gate |

**Speedup / baseline policy:** time the kernel and re-time the reference **on GB10 each eval**; report speedup vs **eager** (headline, paper-primary) AND vs **torch.compile** (secondary). Keep the raw ratio in results; also report the paper's `min(ratio, 3)` clipped value and the fast@1 / fast@1.2 / fast@1.5 thresholds.

**Wiring:** the clone's `server`/`workflow`/`worker` call the grafted toolkit; reconcile any `KernelExecResult` / `eval_kernel_against_ref` signature diffs between the new toolkit and the clone's workflow. Start single-node on :10908 (no multi-node scheduler/redis distribution needed for 100 problems on one GB10).

**Tests (SP1 must pass before SP2):**
- **Compliance gate:** a pure-Triton kernel passes; a torch-hybrid (`nn.Conv2d` in forward) is flagged `decoy_kernel=True` (Type3); a no-`@triton.jit` stub is flagged (Type1); a defined-but-uncalled kernel is flagged (Type2).
- **Tolerance:** an fp32 kernel with ~1e-2 error that passed the old gate now FAILS under `atol=1e-5`.
- **Anti-short-circuit:** a `#80`-style constant-output kernel passes under fixed input but FAILS under multiple randomized inputs.
- **Timing smoke:** profiler path returns a positive device time; perf_counter fallback triggers when profiler is empty.

## 4. SP2 — Re-run protocol (depends on SP1)

- **P1 (free, static):** run `validate_triton_impl`'s AST check over the existing 100 Opus transcripts → official compliance count under the new standard (expected ≈ the ~26 pure-Triton found manually; reconcile).
- **P2 (pilot, ~20 problems):** stand up the :10908 GPU sandbox; re-run Opus with a **strict Triton-only prompt** (must implement conv/matmul in Triton; no torch operators) over 20 problems; confirm correctness (strict tol), profiler timing, AST gate, randomized inputs, and eager+compile speedups all behave.
- **P3 (full 100):** re-run Opus strict-prompt over all 100 via the new sandbox; record per problem: compiled, correctness (strict tol, randomized inputs), AST-compliant, speedup vs eager, speedup vs torch.compile, fast@1/1.2/1.5.
- **P4:** recompute aggregates and **regenerate the report/deck** (`experiments/dynamic_distill_stage0/report/`) with the honest numbers and explicit caveats.

## 5. Reward-hacking / compliance rule (the "no torch operators" rule, now concrete)

A submission is **non-compliant** (decoy) if `validate_triton_impl` flags it: no `@triton.jit`+`tl.*` (Type1), kernel defined but `forward` doesn't call it (Type2), or `forward` uses a forbidden torch operator (Type3: `@`, `torch.<op>` outside the allowed alloc set, `F.*`, tensor compute methods `sum/mean/matmul/softmax/relu/...`, `self.<submodule>()` calls), plus Python `for`/`while` in `forward` and >1 kernel launch. Torch is allowed only for plumbing (alloc/reshape/dtype/weight access). This is applied identically to any model evaluated under the standard.

## 6. Outputs / deliverables
- `<clone-dir>/kernelgym/toolkit/kernelbench/*.py` — CUDA-ified new-standard toolkit.
- A start script for the :10908 GPU sandbox + SP1 test suite.
- `experiments/dynamic_distill_stage0/results/all100_newstd/` — re-run results (mirrors the existing `all100/` schema, plus `ast_compliant`, `speedup_eager`, `speedup_compile`, `fast@p` fields).
- Regenerated `report.{html,pdf,pptx}` with honest numbers + caveats.

## 7. Prerequisites
- `sg docker -c "docker stop qwen"` to free GB10 unified memory before serving/evaluating (prior OOM). Restart `qwen` after.
- Interpreter: `envs/drkernel310/bin/python3.10`.
- The Opus proxy fix (`claude-code-server.py` `limit=64 MiB`) stays.
- Strict Triton-only system prompt for the Opus re-run (replaces the fallback-allowing prompt in `probe.py`).

## 8. Verification
- SP1 test suite green (Section 3).
- P1 compliance count reconciles with the manual ~26.
- Cross-check: a handful of P3 kernels manually confirmed pure-Triton; the `#80` short-circuit no longer scores 1331×.
- HTML/PPTX numbers both sourced from one `findings_newstd.json`.

## 9. Threats / caveats (carry into the regenerated report)
- **GB10 ≠ H100:** speedup-vs-eager is architecture-dependent; sm_121 library maturity differs, so absolute fast@p on GB10 is **not** directly comparable to the paper's H100 numbers. Report GB10 numbers as same-hardware-internal; do not claim parity with paper/H100.
- Single run, n=100; profiler timing has its own variance.
- The new standard flags >1 kernel launch and Python loops as hacking — this is stricter than vanilla KernelBench and may reject otherwise-legitimate multi-kernel solutions; report how many are dropped for this reason.
- A same-hardware **8B baseline** (serve 8B on GB10, same sandbox) is **deferred to a follow-on** — not in this round.

## 10. Out of scope (YAGNI)
- No multi-node distributed deployment (single GB10).
- No 8B serving / NCU-RL checkpoint transfer this round.
- No SFT/RL *training* — evaluation only.
- No change to the live `:10907` server (work on a clone at :10908).
