# GEAK-style Triton Loop on :10908 — Raise Opus's Pure-Triton Ceiling (no training)

**Date:** 2026-06-03
**Status:** Design (approved)
**Owner:** eason
**Builds on:** the new-standard GPU sandbox (`baseline/KernelGYM-gpu-newstd`, :10908) and `experiments/dynamic_distill_stage0/probe_newstd.py` (the basic iterate loop). Reference: GEAK (arXiv 2507.23194) — a Reflexion-style, inference-time-only Triton kernel agent.

## 1. Goal & success metric

Measure (and raise) **Opus's ceiling at writing correct, fast, *pure-Triton* kernels — with NO model training**, by upgrading the basic single-chain loop into a GEAK-style loop: Generator → rich Reflector → Evaluator → Optimizer, plus RAG knowledge injection. The basic-loop pilot is the lower bound (e.g. `12_Gemm` = 1.69× correct+compliant; 1/5 strict so far). 

**Success metric:** on a fixed ~8-problem GEMM/Matmul fast set, the GEAK loop should (a) raise the **correct-AND-compliant** rate and (b) raise **speedup** on the already-solved ones, vs the basic loop on the *same* problems. That delta quantifies how much ceiling better scaffolding unlocks without training.

## 2. What the basic loop has vs what GEAK adds

`probe_newstd.py` today = Generator + Evaluator + a *thin* Reflector (feedback = compiled/correct/ast_compliant/speedup + generic reminder), single chain, stop-at-first-success. GEAK adds:
- **Rich Reflector** — feed the *specific* failure: AST violation line (already returned by `:10908`), **numerical diff** (max abs err + mismatch location), compile error, coarse perf.
- **Optimizer phase** — don't stop at first correct; spend rounds making it *faster* (`@triton.autotune` / candidate configs), keeping the fastest correct+compliant.
- **RAG knowledge injection** — prepend retrieved Triton templates/examples (GEAK: knowledge injection alone → ~52% call accuracy).
- (Parallel pass@k — GEAK's biggest lever — is **deferred to v2**.)

## 3. Architecture (Approach A — new module reusing existing clients)

All under `experiments/dynamic_distill_stage0/geak/`:

- **`geak_loop.py`** — orchestrator. Per problem: **Correctness phase** then **Optimize phase**; returns the best result. Reuses `ask_opus` (Opus via `:8001` claude server) and an eval client pointed at `:10908`.
- **`reflector.py`** — `build_feedback(eval_result) -> str`. Composes rich feedback from the eval dict: AST violation line(s), numerical diff (`max_abs_err` + first-mismatch summary), compile/runtime error, coarse perf. Falls back gracefully when a field is absent.
- **`rag.py`** — `retrieve(problem_name) -> list[str]`. A small curated, on-disk store of pure-Triton reference kernels (matmul, reduction, softmax, layernorm, elementwise, GEMM-epilogue-fusion) sourced from Triton tutorials / rkinas/triton-resources / FlagGems (Apache-2.0). Retrieval by op-keyword match on the problem name; returns the top-few templates to prepend to context. Keep it a flat dict/file store (no vector DB for v1).
- **`eval_client.py`** — thin `:10908` `/evaluate` client (task_id, reference_code, kernel_code, entry_point, backend=triton, reference_backend in {pytorch, torch_compile}). Returns the full result incl. `decoy_kernel`, `correctness`, `speedup`, and (after the sandbox tweak below) `max_abs_err`/`mismatch`.
- **Sandbox tweak** (`baseline/KernelGYM-gpu-newstd/kernelgym/toolkit/kernelbench/correctness.py`): on a correctness failure, compute and surface `max_abs_err` and a short mismatch summary (e.g. fraction of elements failing, first bad index) in the `/evaluate` response metadata, so the Reflector can feed the numerical diff. (Today it only returns a bool + error string.)

## 4. Phases & data flow

```
problem
  └─ rag.retrieve(name) → templates
  └─ Correctness phase (≤ N rounds, default N=5):
       Generate(system + strict-Triton prompt + templates + prior feedback)
       → eval_client(:10908)
       → if correct AND ast_compliant: advance
         else: reflector.build_feedback(result) → append → regen
  └─ Optimize phase (≤ M rounds, default M=3), only if correct+compliant reached:
       ask Opus to add @triton.autotune configs / propose K block/warp/stage configs
       → eval each candidate (:10908) → keep fastest correct+compliant
  └─ record best: {correct, ast_compliant, speedup_eager, speedup_compile,
                   rounds_to_correct, rounds_to_best, kernel_code}
```
Per-op unit testing is encouraged via the prompt (write + check each `@triton.jit` against its torch reference before fusing); v1 keeps it prompt-level (no separate auto-runner) to bound scope.

## 5. Metrics / output

Write to `experiments/dynamic_distill_stage0/results/geak_fastset/` (transcripts + results.jsonl), mirroring the existing schema plus `rounds_to_correct`, `rounds_to_best`, `speedup_compile`. Aggregate report compares, per problem, **GEAK loop vs basic-loop pilot** on the same fast-set problems: correct+compliant rate, median/geomean speedup (eager + compile), avg rounds-to-correct.

## 6. Validation set (~8 GEMM/Matmul fast set)

Fixed list, chosen to measure both the Optimizer lift and the feedback/RAG lift:
- **~5 that were B1-compliant** (Opus can already do pure-Triton → test the Optimizer's speedup gain): `12_Gemm_Multiply_LeakyReLU`, `29_Matmul_Mish_Mish`, `40_Matmul_Scaling_ResidualAdd`, `63_Gemm_ReLU_Divide`, `76_Gemm_Add_ReLU`.
- **~3 GEMM/Matmul that were B1 non-compliant** (test whether rich feedback + RAG converts them to pure-Triton): pick from the B1 non-compliant Gemm/Matmul (e.g. `30_Gemm_GroupNorm_Hardtanh`, `59_Matmul_Swish_Scaling`, `62_Matmul_GroupNorm_LeakyReLU_Sum`).
(Final list confirmed in the plan against `ast_regrade.json`.)

## 7. Concurrency

The GEAK loop shares `:8001` (claude server) and `:10908` (KernelGYM) with the running basic pilot. **Do not run them concurrently.** The GEAK run waits until the pilot finishes (or the pilot is paused). The plan's first run-step checks no `probe_newstd.py` is active.

## 8. Out of scope (v1 / YAGNI)
- Parallel pass@k (the biggest GEAK lever) — deferred to v2 once the sequential loop is validated.
- Conv-family problems — fast set is GEMM/Matmul only.
- Any model training (SFT/RL) — this phase is inference-time ceiling measurement only.
- Vector-DB RAG — flat keyword store for v1.

## 9. Testing
- `reflector.build_feedback`: given crafted eval dicts (AST violation / numerical-mismatch / compile error) → asserts the message contains the specific line/err/diff.
- `rag.retrieve`: op-keyword → returns the expected template(s); unknown op → empty/generic.
- Sandbox tweak: a kernel with a known ~5e-3 error returns a `max_abs_err` ≈ 5e-3 in the response.
- `geak_loop` phase transitions with a **mock** Opus+eval client (no GPU/API): fail→reflect→regen advances; correct+compliant triggers Optimize; Optimize keeps the fastest correct candidate.
- Integration: run the ~8-problem fast set end-to-end (after the pilot), produce results + the vs-basic-loop comparison.

## 10. Prerequisites
- `:10908` sandbox up; `:8001` claude server up; `docker stop qwen` for GB10 memory (as in the pilot).
- Interpreter `envs/drkernel310/bin/python3.10`; reuse the `claude-code-server.py` 64 MiB readline fix.
