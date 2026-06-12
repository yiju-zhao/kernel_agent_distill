# Path migration map (2026-06-04 restructure)

Historical docs (distill/progress/*.md, old specs, session transcripts) reference pre-restructure
workspace paths. They are append-only and intentionally NOT rewritten. Translate with this table
(old paths relative to /home/yubaifeng/e84381970):

| Old | New |
|---|---|
| experiments/dynamic_distill_stage0/        | drkernel-lab/distill/ |
| utils/claude-code-server.py                | drkernel-lab/serving/claude-code-server.py |
| qwen-serve/                                | drkernel-lab/serving/qwen/ |
| spark-cluster/                             | drkernel-lab/cluster/ |
| scripts/                                   | drkernel-lab/tools/ |
| docs/                                      | drkernel-lab/docs/ |
| baseline/python_compat/                    | drkernel-lab/rl-baseline/python_compat/ |
| baseline/{launch,run}_*_ncu.sh             | drkernel-lab/rl-baseline/ |
| baseline/KernelGYM-gpu-newstd/             | drkernel-lab/sandbox/gpu-kernelgym/   (original deleted after cutover; was flat at sandbox/ until 2026-06-12) |
| archive/transfer_yubaifeng/INSTALL_yubaifeng.md | drkernel-lab/setup/INSTALL.md |
| (redis cwd) experiments/.../dump.rdb       | run/dump.rdb |

## The three KernelGYM trees (do not confuse)

| Tree | Role |
|---|---|
| drkernel-lab/sandbox/gpu-kernelgym/ (was baseline/KernelGYM-gpu-newstd, flat at sandbox/ until 2026-06-12) | NEW-standard eval sandbox (:10908): AST gate validate_triton_impl.py, dtype-aware tol, randomized inputs, diff-feedback correctness.py. (Its unused vendored `drkernel/` RL-training subtree was removed 2026-06-11 — superset in the PARKED legacy tree below, or git history ≤ `094ce5c`. NPU sibling variants live beside it — see sandbox/README.md.) |
| archive/drkernel-paper/KernelGYM-upstream-sync-ncu (workspace, PARKED 2026-06-04)   | LEGACY :10907 runtime — public clone @ ffd55e9; repo carries pin+patches in rl-baseline/ |
| archive/drkernel-paper/third_party/KernelGYM (workspace, PARKED 2026-06-04)                  | H100-transfer data carrier (training parquet), NOT a sandbox |
