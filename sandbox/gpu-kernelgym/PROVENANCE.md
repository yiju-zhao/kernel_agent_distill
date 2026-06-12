# Provenance

This tree is a working CUDA port of the **new KernelGYM evaluation standard**:
- Base: clone of the GB10 KernelGYM deployment (upstream lineage: https://github.com/brucexi999/KernelGYM)
- Grafted (2026-06-02) from the NPU build `Triton-Training-kernelgym-sandbox.zip`
  (kept at workspace `archive/`): `kernelgym/toolkit/kernelbench/{correctness,profiling,timing,
  pipeline,triton_detect,validate_triton_impl}.py` — dtype-aware tolerance, static AST
  reward-hacking gate, randomized per-trial inputs, profiler timing.
- Local additions: `correctness.py` numerical-diff feedback (`outputs_diff` → metadata.diff,
  2026-06-03, for the GEAK reflector); `start_gpu_newstd.sh`.
- Design/spec: `../../docs/superpowers/specs/2026-06-02-kernelgym-gpu-newstd-and-rerun-design.md`
- Known gate gaps (next rev): `../../distill/results/geak_conv_probe_xhigh/hack_probe/REPORT.md`
  ("Gate note" — Rule-B wrapper scanning).
Not a git repo of its own; versioned as part of drkernel-lab.

2026-06-11: the `drkernel/` subtree (RL training codebase that rode along with the
deployment clone; never imported by the :10908 eval server, which uses only
`kernelgym/`) was removed from this repo. A superset copy (incl. verl's `.git` and
data dirs) lives at workspace `archive/drkernel-paper/KernelGYM-upstream-sync-ncu/drkernel/`;
the source-only copy remains in git history (commits ≤ `094ce5c`).
