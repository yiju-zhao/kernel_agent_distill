# DrKernel Dynamic Distillation — Student Training Plan

> **Status**: Planning · 2026-06-04
> **Context**: Stage-0 proved Opus 4.8 + GEAK scaffold achieves 4/4 pure-Triton conv strict-pass
> (3/4 beat cuDNN). This document captures the research findings that inform how to train
> a small open-source model (Qwen3.6-27B) to replace Opus as the kernel-generation engine.

---

## 1. Key Findings from Stage-0

### 1.1 Teacher is Agentic, Not a Single-Pass Generator

Opus is invoked via `serving/claude-code-server.py` → `claude -p` (Claude Code CLI).
The proxy passes **no tool-restriction flags**, so Claude Code runs with its full toolset.
Transcript audit (`~/.claude/projects/-tmp-opus-server-scratch/`, 360 sessions):

| Tool | All 360 sessions | xhigh conv-probe window (28 sessions) |
|---|---|---|
| **WebSearch / WebFetch** | **0** | **0** |
| Bash | 1242 | 368 |
| Write | 528 | 96 |
| Read | 552 | 172 |
| Edit | 227 | 53 |

**Inference was fully offline** (zero web search).  
But the model wrote and executed diagnostic/benchmark scripts on the GB10 GPU *during
generation* (`/tmp/opus_server_scratch/` contains 100+ model-authored files:
`exp_tf32.py`, `sweep_nw.py`, `verify_*.py`, `bench_convt3d.py`, …).
The comments in the winning kernels ("GB10 winner ~1.53×", "BN128/nw8 (1.13×) >> nw4")
come from these live measurements.

**The teacher = Opus + Claude Code agentic harness with local execute-and-measure.**
Cross-arm comparisons remain valid (same proxy for all arms).
The NOT-HACKED verdict is unaffected (audits the submitted artifact, not how it was generated).

### 1.2 The GEAK Scaffold Already Externalizes the Outer Loop

The Python GEAK loop hard-codes:
- Correctness phase: Generate → Evaluate(:10908) → 4-channel Reflect → Regenerate (≤5 rounds)
- Optimize phase: speedup-guided iteration with revert on regression (≤3 rounds)
- Reflector channels: (1) verdict summary, (2) compile/runtime errors, (3) AST violation list,
  (4) numerical diff localization (max_abs_err / n_mismatch / first_bad_index)
- RAG injection: conv template (im2col + tl.dot skeleton) auto-attached to conv problems

This externalization means the **student model's job is reduced to single-turn generation**:
given structured context → output a `ModelNew` kernel. No tool calling required for Phase 1.

### 1.3 What CUDA Agent (arXiv:2602.24286) Teaches Us

ByteDance trained Seed1.6 (23B active / 230B MoE) on CUDA kernel generation using:
- **Hard-coded scaffold**: `SKILL.md` (4-step workflow text) + 3 fixed tool scripts
  (`compile.sh`, `utils.verification`, `utils.profiling`) — NOT a free-form Bash shell
- **Verification monkey-patch**: `block_torch_functional()` context manager blocks all
  `torch.nn.functional.*` at runtime during `ModelNew.forward()` — analogous to DrKernel's
  AST decoy gate
- **4-stage training**: single-turn warm-up → RFT (rejection fine-tuning) → value
  pretraining → agentic PPO
- **Discrete reward**: r ∈ {-1, 1, 2, 3} with 5% speedup threshold (NOT raw ratio)

Key ablation: removing the agent loop drops faster-rate from **96.8% → 14.1%**.
Removing robust reward: 96.8% → 60.4%.

**Critical insight**: the agent loop is essential, but it can be a *hard-coded scaffold*
rather than free-form tool calling. CUDA Agent's tools are 3 fixed scripts, not Bash.

### 1.4 What GEAK (arXiv:2507.23194) Teaches Us

AMD's inference-time framework (no training) with Generator → Evaluator → Reflector →
Optimizer, using frontier LLMs. Module ablation on TritonBench-revised:

| Knowledge Inject | 1-shot | Optimizer | Exec Acc |
|---|---|---|---|
| ❌ | ❌ | ❌ | 8.70% |
| ✅ | ❌ | ❌ | 20.11% |
| ✅ | ✅ | ❌ | 27.17% |
| ✅ | ✅ | ✅ | **40.76%** |

**Knowledge injection is the single largest contributor** (8.7% → 20.1%).
DrKernel's RAG conv template injection is exactly this module.

### 1.5 Agentic SFT/RL Reliably Lifts Tool Use at 7–35B Scale

| Work | Base | Method | Result |
|---|---|---|---|
| ARTIST (arXiv:2505.01441) | Qwen2.5-7B | Outcome GRPO, no step supervision | tau-bench: 0.12→0.26 (2.17×); +22% absolute |
| AgenticQwen-30B-A3B (arXiv:2604.21590) | Qwen3-30B-A3B | Agentic RL | TAU-2 Avg@4: 47.4 vs 235B=52.0 |
| Qwen3-Coder-Next (arXiv:2603.00729) | Qwen3-Next 80B-A3B | Continued PT → Agentic SFT → Exec-feedback RL | SWE-bench Verified ~70.6% |

Model size is **not** the bottleneck. Qwen3.6-27B can learn tool calling.

### 1.6 Why Not Train on Opus Tool-Calling Traces Directly?

Opus's internal loop traces contain 100+ exploratory scripts per session — failed attempts,
parameter sweeps, debugging dead-ends. Direct SFT on these teaches **inefficient exploration
behavior** (write `exp4.py`, `exp4b.py`, `exp4c.py`…) rather than high-quality generation.

CUDA Agent solves this with RFT: filter trajectories to reward > 0 only, then SFT.
DrKernel's Phase 1 achieves the same by extracting only the **clean (context, kernel) pairs**
from GEAK rounds that led to strict-pass.

---

## 2. Student Model

### Primary: Qwen3.6-27B-FP8 (dense)

Already served locally via vLLM on GB10 (`serving/qwen/serve_node.sh`).

**Independent benchmark evidence** (for prior-gen siblings, not Qwen3.6 itself):
- BFCL V4: best in-band dense Qwen (Qwen3-32B) at 48.71% overall vs Claude Opus 4.5 at
  77.47% — gap of ~29 points. Qwen3.6 not yet on BFCL.
- SWE-bench Verified (same mini-SWE-agent scaffold): Qwen2.5-Coder 32B → 9.0% vs
  Opus ~77% (~8× gap off-the-shelf). Vendor-reported Qwen3.6-27B = 77.2% but on Qwen's
  own scaffold, not independently reproduced.

**Key distinction**: the 8× SWE-bench gap is an *agentic* gap (model must orchestrate tools).
DrKernel Phase 1 collapses this to a *code generation* gap by externalizing orchestration.

### Secondary (ablation): Qwen3.6-35B-A3B (MoE, 35B total / 3B active)

BFCL independent data shows MoE is weaker on multi-turn function calling than Dense
(gap to Opus: ~38 multi-turn vs ~21 for Dense). Useful as experimental comparison but
27B Dense is the primary target.

---

## 3. Training Phases

### Phase 0: Establish Baselines and Harden Scaffold (This Week)

**Goal**: Verify student capability floor before any training. Confirm scaffold quality.

**Actions**:

1. **Write `TRITON_SKILL.md`** — equivalent to CUDA Agent's SKILL.md, encoding DrKernel's
   learned conv-kernel patterns:

   ```
   Step 1: Identify operator chain from model.py
   Step 2: Implement im2col NHWC layout + tl.dot GEMM
     - tf32 pre-round: ai = (ai + 0x1000) & -8192 before tl.dot
     - @triton.autotune with GB10-validated configs
   Step 3: Evaluate via KernelGYM :10908
     - decoy_kernel=True → remove ALL torch compute ops from forward()
     - numerical diff → check tf32 alignment and index math
   Step 4: Optimize epilogue fusion until speedup > 1.0×
   ```

2. **Zero-shot baseline**: Run Qwen3.6-27B + TRITON_SKILL.md + GEAK scaffold on 10 conv
   problems. Target metric: strict-pass rate.
   - Expected: ~20–40% based on GEAK knowledge-injection ablation
   - If < 15%: improve SKILL injection quality first

3. **Verify GEAK scaffold works with Qwen's output format** (different from Opus's verbosity).

**Success criteria**: ≥ 1 conv strict-pass from zero-shot Qwen3.6-27B.

---

### Phase 1: SFT on Opus GEAK Traces (2–4 Weeks)

**Goal**: Teach Qwen to generate pure-Triton conv kernels given structured context.
No tool calling required — scaffold handles orchestration.

**Training data construction**:

From existing GEAK transcripts, extract per-round (context, kernel) pairs:

```python
for transcript in geak_conv_probe_xhigh_transcripts:
    for round in transcript.rounds:
        if round.eval.correct and round.eval.ast_compliant:  # strict-pass
            training_example = {
                "input": {
                    "problem_spec": transcript.problem.description,
                    "skill_text": TRITON_SKILL_MD,
                    "knowledge": conv_template + tf32_notes,
                    "prev_kernel": round.prev_kernel_or_none,
                    "reflector_feedback": {
                        "verdict": round.prev_eval,
                        "ast_violations": round.prev_violations,
                        "diff": round.prev_diff,
                        "error": round.prev_error,
                    }
                },
                "output": round.kernel_code  # ModelNew implementation
            }
```

**Filtering (RFT-style)**:
- Include only rounds where `correct=True AND ast_compliant=True`
- Prefer rounds with `speedup > 1.0×`
- Include corr2 (the round that fixed decoy) to teach "how to recover from torch fallback"

**Data scale**: current 4 conv problems × ~3 rounds each = ~12 examples (too few).
Scale up by running Opus GEAK on more conv problems. Target: 50–100 strict-pass examples.
The existing all-100 sweep (`results/all100_newstd/`) has Level-2 GEMM/matmul solutions
that also qualify.

**Training recipe**:
- Base: Qwen3.6-27B (or instruct variant)
- Format: standard chat SFT, system = TRITON_SKILL_MD, user = problem + context,
  assistant = kernel_code
- Steps: 500–2000 (small dataset, avoid overfitting)
- LR: 1e-5 with cosine decay

**Evaluation**:
- Hold-out set: 4 conv problems (same as xhigh probe) + 4 unseen conv variants
- Metric: strict-pass rate on hold-out, speedup distribution
- Compare: SFT model vs zero-shot Qwen3.6-27B vs Opus teacher

**Expected outcome**: strict-pass rate 30–60% (vs ~0% zero-shot off-the-shelf for hard cases,
vs 100% Opus teacher). If < 20%, investigate whether training data volume or SKILL quality
is the bottleneck.

---

### Phase 2: Outcome RL with GEAK Scaffold (1–2 Months)

**Goal**: Internalize the optimize-for-speedup objective; surpass SFT ceiling.
Teach the model to go beyond kernel correctness to beat cuDNN.

**Algorithm**: GRPO (Group Relative Policy Optimization, from DeepSeek-R1 / ARTIST)
- **No critic network** — avoids the actor+critic dual-model memory pressure on GB10
- Outcome reward only (no step-level supervision)
- Proven at 7B (ARTIST: doubles tau-bench accuracy) and 30B (AgenticQwen)

**Reward function** (adapted from CUDA Agent's discrete scheme):

```python
def reward(eval_result):
    if not eval_result.correct or eval_result.decoy_kernel:
        return -1   # fail or pure-Triton violation
    speedup = eval_result.speedup
    if speedup < 1.0:
        return 1    # strict-pass but slower than cuDNN
    elif speedup < 1.2:
        return 2    # strict-pass + beats cuDNN
    else:
        return 3    # strict-pass + significantly beats cuDNN (>20%)
```

Discrete reward rather than raw speedup ratio — CUDA Agent ablation shows this is critical
(continuous reward drops faster-rate from 96.8% to 60.4%).

**Environment**: GEAK scaffold as the fixed execution environment.
- Model generates kernel → scaffold submits to KernelGYM :10908 → reward signal
- No tool calling during RL: scaffold still manages compile/eval/profile loop
- Rollout budget: 5 GEAK rounds per problem (same as Phase 1 SFT config)

**Training setup**:
- Initialize from Phase 1 SFT checkpoint
- Problem distribution: 60% conv family, 40% GEMM/matmul (to maintain breadth)
- Batch: 4–8 problems per update, 4 rollouts per problem
- Estimated GPU memory: ~80–90GB (single Qwen3.6-27B + GRPO overhead, fits GB10)
- Training horizon: 200–500 update steps

**Evaluation cadence**: every 50 steps, eval on 8 conv hold-out problems.

**Expected outcome**:
- Strict-pass rate ≥ 50% on conv family (vs Phase 1 ~30–60%)
- Some >1× speedup solutions (vs Phase 1 which may plateau at correct but slow)

---

### Phase 3: Open Tool Calling (Optional, 2–3 Months Out)

**Goal**: Recover the adaptive exploration capability lost by externalizing the scaffold.
Enable the student to self-direct diagnostic runs on new hardware or new operator types.

**Why this matters**: Phase 1+2 are bounded by what the scaffold covers. If a new problem
type falls outside the SKILL.md and conv template, the model has no fallback exploration.
Phase 3 breaks that ceiling.

**Why not do this in Phase 1**: Opus's traces contain ~100 exploratory scripts per session,
most of them failures. Direct imitation teaches inefficient exploration. RL (Phase 2)
teaches the model what *effective* action sequences look like through reward signal.

**Approach**:
1. Start from Phase 2 checkpoint (model knows how to generate good kernels)
2. Add Bash/Write/Read tools to the model's tool set (same interface as Claude Code)
3. Define a `TRITON_SKILL.md` that includes tool use steps (analogous to CUDA Agent's
   SKILL.md with `bash utils/compile.sh` etc.)
4. GRPO RL with the same reward function — now the model can also call tools
5. The model will learn to use tools efficiently (only when needed) because wasted
   tool calls don't produce reward

**Reference**: CUDA Agent Stage 4 (Agentic PPO after RFT initialization).

**Hardware note**: tool-calling RL requires the model to run many more tokens per rollout.
May need to reduce batch size or use vLLM for inference.

---

## 4. Architecture Summary

```
┌─────────────────────────────────────────────────────────────────┐
│  Phase 0: Baseline                                               │
│  Qwen3.6-27B (zero-shot) + TRITON_SKILL.md + GEAK scaffold      │
│  → measure floor, validate scaffold compatibility                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Phase 1: SFT (single-turn, no tool calling)                     │
│  Input:  problem + SKILL + knowledge_injection + reflector_fb    │
│  Output: ModelNew kernel code                                    │
│  Data:   ~50–100 strict-pass (context, kernel) pairs from Opus   │
│  Filter: correct=True AND ast_compliant=True (RFT-style)         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Phase 2: Outcome RL / GRPO (no tool calling, scaffold-driven)   │
│  Reward:  {-1, 1, 2, 3} based on strict-pass + speedup tier     │
│  Env:     GEAK scaffold submits to KernelGYM :10908             │
│  Algo:    GRPO (no critic, fits GB10 121.7GB unified memory)     │
│  Init:    Phase 1 SFT checkpoint                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  Phase 3: Agentic RL (open tool calling, optional)               │
│  Init:    Phase 2 checkpoint                                     │
│  Tools:   Bash / Write / Read (same as Claude Code interface)    │
│  Reward:  same discrete scheme                                   │
│  Goal:    break scaffold ceiling, handle unseen operator types   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Key Design Decisions and Rationale

### Why hard-coded scaffold (not free-form tool calling) for Phase 1+2

- The GEAK scaffold IS the hard-coded scaffold — already validated on 4/4 conv problems
- Task space is highly convergent (conv family): scaffold coverage is near-complete
- Externalized intelligence (scaffold) ≠ model capability ceiling for Phase 1
- Training is simpler, data is cleaner, feedback loop is faster

### Why discrete reward (not continuous speedup)

CUDA Agent ablation: continuous speedup reward → faster-rate drops 96.8% → 60.4%.
Reasons: reward hacking via tiny speedups, cross-problem normalization issues,
instability in early training when speedups are near-zero.

### Why GRPO (not PPO)

- PPO requires actor + critic = 2 × Qwen3.6-27B simultaneously (~60–80GB each)
- GB10 has 121.7GB unified memory — PPO is tight, GRPO is comfortable
- ARTIST showed GRPO achieves 2× tau-bench improvement on 7B without a critic
- CUDA Agent uses PPO with 128 H20 GPUs — a different resource regime

### Why not SFT on Opus tool-calling traces directly

- Opus wrote 100+ exploratory scripts per session, most are failures
- SFT on failures teaches inefficient exploration behavior
- Phase 2 GRPO will teach efficient tool use from reward signal, not imitation

---

## 6. Relation to CUDA Agent and GEAK Papers

| Component | CUDA Agent | GEAK | DrKernel |
|---|---|---|---|
| Outer scaffold | SKILL.md (text) | 4 modular agents (code) | GEAK loop (code, harder) |
| Inner tool use | 3 fixed scripts | LLM API calls | Opus: free Bash; Student: none (Phase 1-2) |
| Target language | CUDA C++ | Triton | Triton |
| Training method | 4-stage PPO | None (inference only) | SFT → GRPO |
| Reward | Discrete {-1,1,2,3} | N/A | Discrete {-1,1,2,3} adapted |
| Torch fallback guard | Runtime monkey-patch | None | Static AST gate (+ runtime verify) |
| Base model | Seed1.6 (23B active) | Frontier LLMs | Qwen3.6-27B |

**DrKernel's comparative advantage**:
- CUDA Agent trains on CUDA (harder than Triton, less structured)
- GEAK does Triton but with no training
- DrKernel is the first **Triton-specific hard-coded scaffold + small model RL** system
- The conv SKILL.md (to be written) is more specialized than CUDA Agent's generic CUDA SKILL

---

## 7. Open Questions

1. **Phase 0 baseline**: Will Qwen3.6-27B + SKILL injection reach ≥1 strict-pass zero-shot?
   If not, the SKILL text itself needs revision before Phase 1 SFT.

2. **Data scale**: 50–100 SFT examples may be insufficient. Should we run more Opus GEAK
   rounds across Level-2 conv problems to build a larger training set?

3. **Format fidelity**: Opus outputs verbose markdown-wrapped kernels; Qwen outputs
   clean Python. Does the SFT format need normalization?

4. **Speedup gap**: Opus achieves 1.3–1.5× on conv. Phase 1 SFT may only learn
   correctness, not speedup. Phase 2 GRPO with reward tier 3 (>1.2×) should address this.

5. **ConvT3d speed**: All arms achieve < 0.5× on problem 100. Neither the scaffold nor the
   student model has a clear path to beat cuDNN on 3D transposed conv. May need a dedicated
   ConvT3d optimization phase with im2col recipe adaptation.

---

## 8. References

- CUDA Agent: arXiv:2602.24286 (ByteDance/Tsinghua, 2026-02)
- GEAK: arXiv:2507.23194 (AMD, 2026-07)
- ARTIST (agentic RL for tool use): arXiv:2505.01441 (Microsoft Research, 2025-05)
- AgenticQwen: arXiv:2604.21590 (Alibaba, 2026-04)
- Qwen3-Coder-Next: arXiv:2603.00729 (Qwen Team, 2026-03)
- DrKernel Stage-0 results: `distill/results/geak_conv_probe_xhigh/hack_probe/REPORT.md`
- DrKernel Stage-0 progress log: `distill/progress/2026-06-04.md`
- Qwen3.6 model cards: huggingface.co/Qwen/Qwen3.6-27B, /Qwen3.6-35B-A3B
- BFCL V4: gorilla.cs.berkeley.edu/leaderboard.html
- CUDA Agent repo: github.com/BytedTsinghua-SIA/CUDA-Agent
