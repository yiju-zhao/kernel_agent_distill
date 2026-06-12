# sandbox/ — KernelGYM eval-server variants

Three self-contained deployments of the same upstream KernelGYM (hkust-nlp DrKernel),
forked per hardware/eval-policy. They are siblings, not layers — **do not merge them**:
each tree ships whole to its target machine, so the duplicated scaffold is intentional.

| Variant | Hardware / backend | Gate | Deployed where | What genuinely differs |
|---|---|---|---|---|
| `gpu-kernelgym/` | CUDA / Triton | strict Triton-only AST gate | GB10, **:10908** — `bash gpu-kernelgym/start_gpu_newstd.sh` | `ncu_profile.py` (Nsight Compute), nvidia-smi diagnostics |
| `npu-kernelgym/` | Ascend / CANN | same strict gate | China-side verifier (via VPS relay) | `msprof_profile.py`, npu-smi diagnostics, `npu_verify_worker.py`, `cann_atb_env.sh` |
| `npu-kernelgym-torchtriton/` | Ascend, default `backend="torch"` | **no** Triton-only gate (accepts torch / mixed / Triton; opt back in with `run_triton_detection=true`) | China-side (relaxed eval) | derived from `npu-kernelgym/` 2026-06-11 |

Lineage: the GPU tree grafted the new-standard toolkit *from* the NPU build on
2026-06-02 — see `gpu-kernelgym/PROVENANCE.md`. Cross-site verdict contract:
`../docs/distributed-inference-verification.md`.

Measured divergence GPU vs NPU (2026-06-12): 65 `.py` files each; **37 byte-identical,
27 真分叉** — concentrated in `utils/gpu_diagnostics.py`, `toolkit/kernelbench/{pipeline,
profiling,correctness}.py`, `worker/subprocess_pool.py`, plus the per-hardware profiler
modules. The deployment scripts (`setup.sh`, `start_worker_*`, `stop_all.sh`, `scripts/`)
are identical upstream scaffold in every tree.

**Diffing caveat:** NPU trees historically carried CRLF line endings (the `.sh` files were
normalized to LF on 2026-06-12; `.py` files still CRLF). Always compare trees with
`diff -r --strip-trailing-cr` or every file will look changed.
