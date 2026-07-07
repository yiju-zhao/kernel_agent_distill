# Curated Ascend conv skill (v1)

Hand-curated from experimental evidence (2026-07-02), NOT a vendored upstream repo.

Contents:
- `skills/triton/triton-ascend-conv/SKILL.md` — correctness-first Ascend conv rulebook.
- `skills/triton/triton-ascend-conv/references/conv2d_tldot_ascend_verified.py` — a
  `tl.dot` implicit-GEMM conv2d **verified correct on the CN Ascend NPU** (5/5 trials,
  pure-Triton) via the relay probe; the recipe earlier agent runs kept failing (0/67).
- `skills/triton/kernel-generator/references/hw-ascend910-9362.md` and
  `triton-ascend-fundamentals.md` — copied from `Just-it/AscendOpGenAgent@595ce70`
  (Apache-2.0, LICENSE included). These are the parts of that bundle that *helped*
  (hw spec + fundamentals / anti-decoy). The design/latency/matmul skills were
  deliberately **dropped** — they biased the model toward complex tl.dot-GEMM kernels
  that overflowed UB / failed correctness (regressed 2 baseline wins).

Rationale: the full Just-it bundle net-regressed conv correctness (2/10 -> 1/10). This
curated subset keeps the useful hardware knowledge, adds the verified conv template,
and enforces correctness-first — the evidence-based fix.
