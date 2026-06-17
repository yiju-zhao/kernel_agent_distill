# Opus as Teacher: Pure-Triton Conv Kernels for Ascend NPU

**10-Problem Correctness Run · Cross-Site Verified · 2026-06-15**
*Internal technical review — DrKernel dynamic distillation (Stage-0)*

Run id: `npu_conv10_xhigh_correct_r3_netretry_20260615`

---

## TL;DR

- **3 / 10 correct (30%)** — all three passing kernels are **pure Triton** and pass the AST decoy gate (`ast_compliant=true`).
- **Speedups are 0.01–0.03×** (slower than the NPU reference) — this is **by design**: a correctness-only run with the optimization phase switched off (`m_optimize=0`). This run answers *"can it be correct,"* not *"is it fast."*
- **Key finding — the technique, not the speed:** Opus independently discovered it must emulate the Ascend Cube unit's reduced-precision matmul via **HF32 (11-bit mantissa) rounding / Veltkamp split (`C=4097`)** to numerically match the torch reference. This was self-discovered across GEAK rounds — a genuine cross-hardware reasoning result.
- This is a **feasibility probe**, not a performance result.

---

## Context — why this experiment

- **DrKernel dynamic distillation:** Claude Opus acts as the *teacher*, generating GPU/NPU kernels under a feedback loop (GEAK).
- **The input set:** 139 KernelBench-style convolution references that the **China NPU side could not pass**. This run targets the **first 10**.
- **Cross-site verification loop:** GB10 (DGX Spark) runs Opus and emits Triton → the kernel ships to the **China Ascend 910 verifier** → the correctness/speedup verdict returns over a VPS relay.
- **The question:** *Can Opus produce correct, pure-Triton convolution kernels on a different ISA (Ascend NPU, not CUDA)?*

---

## Experimental setup

| Knob | Value |
|---|---|
| Teacher | Claude Opus @ **xhigh** effort |
| Harness | GEAK feedback loop |
| Goal | `correct` (no optimization phase, `m_optimize=0`) |
| Max rounds | **3** |
| Hardware | Ascend 910 NPU (`Ascend910_9362`, `npu:1`) |
| Pass gate | correctness **AND** pure-Triton (AST decoy gate) |
| Speedup | `reference_runtime / kernel_runtime` (NPU torch ref re-measured per submission) |
| Problem set | `distill/problems/problems_npu_conv.jsonl` (10 problems: Conv1D / Conv2D / Conv3D + fusions) |

---

## Results at a glance

| # | id | op (reference) | key sizes | status | rounds→correct | speedup |
|--:|----|----------------|-----------|:------:|:--:|--------|
| 1 | 1082 | Conv2D + div + relu | b16, c64, 128×128 | ✅ PASS | 0 (one-shot) | 0.0322× |
| 2 | 1093 | Conv2D + tanh + avgpool | b16, 3→64, k5, 224×224 | ✅ PASS | 1 | 0.0101× |
| 3 | 1108 | Conv2D + abs | b32, 64→128, k3 | ❌ FAIL | — | — |
| 4 | 1203 | dual Conv2D + relu | b64, 256×256 | ❌ FAIL | — | — |
| 5 | 1360 | Conv1D | b16, 1→64, k3, w256 | ✅ PASS | 0 (one-shot) | 0.0140× |
| 6 | 1420 | module_dict iteration | — | ❌ FAIL | — | — |
| 7 | 1532 | Conv1D + embedding + F.conv1d | b32, k3, pad1 | ❌ FAIL | — | — |
| 8 | 154 | Conv1D + clamp | b64, 128→512, k3 | ❌ FAIL | — | — |
| 9 | 1640 | Conv3D (asymmetric k=(3,5,7)) | b1, 3→64 | ❌ FAIL | — | — |
| 10 | 173 | Conv1D + relu | b16, 3→64, w256, k3 | ❌ FAIL | — | — |

**Aggregate: 3 / 10 correct (30%). The 7 fails exhausted all 3 rounds.**

---

## What passed

Three kernels reached correctness; all are pure Triton + AST-clean.

- **1082 — Conv2D + div + relu** — **one-shot** (round 0). Single fused kernel: per-output-row program, static-range taps over (KH, KW, IC), bias/divisor/relu epilogue in fp32.
- **1360 — Conv1D** — **one-shot** (round 0). `conv1d_fma_kernel`, `[BLOCK_OC, BLOCK_OW]` output tile per batch row, address clamping for out-of-bounds taps.
- **1093 — Conv2D + tanh + avgpool** — correct in **1 round** (round 1). **Two-kernel decomposition**: `_conv_kernel` (flattened single tap loop for fast compile) + `_pool_tanh_kernel` (flat elementwise over pooled output; `tanh` synthesized as `2/(1+exp(-2z)) - 1` because `tl.math.tanh` is absent in this Triton build).

**Common shape of the passers:** single or double fused conv, simple epilogue, small-to-medium tensor sizes.

---

## Key insight — HF32 numeric emulation (self-discovered)

**The problem.** The Ascend Cube unit performs matmul in **reduced precision (HF32, 11-bit mantissa)**, not full fp32. A naïve fp32 Triton kernel computes a *more precise* result than the NPU torch reference — so it **fails the numeric-tolerance check** against that reference.

**Opus's fix.** Round every fp32 operand down to HF32 *before* the FMA, so the Triton kernel reproduces the Cube unit's rounding. It found two equivalent ways:

```python
# Variant A — bit manipulation (problems 1082, 1093)
@triton.jit
def _hf32(x):
    # round fp32 -> HF32 (11-bit mantissa), round-nearest-even
    xi = x.to(tl.int32, bitcast=True)
    xi = xi + 0x7FF + ((xi >> 12) & 1)
    xi = xi & -4096            # 0xFFFFF000: keep sign + exp + 11 mantissa bits
    return xi.to(tl.float32, bitcast=True)

# Variant B — Veltkamp split (problem 1360), C = 2^12 + 1
C = 4097.0
bx = C * x
x  = bx - (bx - x)            # drops low mantissa bits -> HF32

# then the FMA uses HF32 operands: 11-bit x 11-bit fits fp32 exactly
acc += _hf32(w)[:, None] * _hf32(x)[None, :]
```

This was **not given in the prompt** — Opus inferred the precision mismatch from failing numeric checks and derived the emulation across rounds. That cross-hardware reasoning is the headline result of the run.

---

## What failed — and why

The 7 failures cluster into three groups:

- **Structural / dynamic Python** — `1420` (module_dict iteration), `1532` (Conv1D + `nn.Embedding` + `F.conv1d`). These need the kernel to model dynamic module structure / a non-conv op, not just a conv loop.
- **Higher-dimensional / heavier** — `1640` (Conv3D, asymmetric kernel `(3,5,7)` — the hardest), `1203` (dual Conv2D at b64, 256×256), `154` (Conv1D, 512 output channels + clamp).
- **Near-miss boundary case** — `173` (Conv1D + relu) **failed even though the simpler `1360` Conv1D and `1082` Conv2D+relu passed.** It sits right at the capability boundary and is plausibly recoverable with more rounds or a targeted hint.

**Interpretation:** at `max_rounds=3`, correctness-only, the wall is structural ops and higher-dim convolutions — not basic fused conv.

---

## Why the kernels are slow (and why that's fine here)

- 0.01–0.03× means the generated kernels are **~30–100× slower** than the NPU reference.
- **Cause:** `GOAL=correct`, `m_optimize=0` → naïve one-element-per-program layouts, no tiling / vectorization / memory-coalescing, plus the HF32 emulation adds per-operand overhead.
- This run **only** answers *"can it be correct."* Performance is a deliberate second phase.
- **Contrast:** the 2026-06-04 **GPU / CUDA** conv probe — same Opus + GEAK scaffolding but *with* the optimization phase — reached **1.3–1.5× over cuDNN** on its conv set. So the perf headroom is real; it just wasn't exercised here.

---

## Takeaways

- ✅ **Feasibility shown:** Opus + GEAK produces correct, pure-Triton, AST-clean conv kernels on Ascend NPU for simple fused convolution.
- ✅ **Cross-hardware numeric reasoning emerges unprompted** (HF32 / Veltkamp), the genuinely novel result.
- ⚠️ **30% ceiling** at `max_rounds=3`, correctness-only.
- ⚠️ **Structural and higher-dim ops are the wall** (module_dict, embedding, Conv3D, heavy dual-conv).
- ⚠️ **No performance story yet** — by design.

---

## Next steps

- Run the already-scripted **`GOAL=fast, max_rounds=5`** variant (`run_npu_conv10_xhigh.sh` with `GOAL=fast`) to get a perf story on the 3 passers.
- Raise `max_rounds` / add a targeted hint for the **173 near-miss**.
- Add explicit handling for **structural ops** (module_dict, embedding) and **Conv3D**.
- Scale beyond 10 toward the full **139-problem** NPU conv set.

---

## Appendix — evidence & reproduce

- **Results:** `distill/results/npu_conv10_xhigh_correct_r3_netretry_20260615/results.jsonl` (10 lines; passers carry full `kernel_code`).
- **Per-round transcripts:** same dir, `transcripts/<id>.json`.
- **Problem set / list:** `distill/problems/problems_npu_conv.jsonl`, `distill/problems/npu_conv10_problem_list.md`.
- **Reproduce:** `LIMIT=10 GOAL=correct MAX_ROUNDS=3 OPUS_EFFORT=xhigh bash distill/geak/run_npu_conv10_xhigh.sh`
- **Recovery:** eval payloads + verdicts are also stored as Redis hashes (`kernelgym_newstd:{task,result}:<id>`).
