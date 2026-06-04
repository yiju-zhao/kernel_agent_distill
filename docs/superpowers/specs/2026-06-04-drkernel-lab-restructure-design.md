# drkernel-lab: Workspace First-Principles Restructure — Design

Date: 2026-06-04 · Status: **approved by user** (repo boundary, no-symlink full transformation, gated deletions, rl-baseline component)

## 1. Goal

Transform `/home/yubaifeng/e84381970` into:
(a) **`drkernel-lab/`** — a self-contained, portable git repo that lets someone **clone it on another machine and continue or reproduce both research efforts** (Opus-teacher dynamic-distillation + 8B RL student path), and
(b) a slim **runtime station** around it (envs, models, third-party runtime, service state).

No symlink compatibility layer. Old references are *fixed*, not papered over. Deletions are allowed but **gated behind verification** (P6 only after P4/P5 green).

## 2. First principles applied

1. **Repo = authored work + irreplaceable evidence + minimum vendored deps needed to run.**
2. **Vendor only what cannot be rebuilt from public source.** `KernelGYM-gpu-newstd` (not a git repo, carries our 4-standard graft, 14 MB clean) → vendor whole. `KernelGYM-upstream-sync-ncu` (public GitHub `brucexi999/KernelGYM` branch `ncu` @ `ffd55e9`, only 2 locally-modified files) → pin + patches + bootstrap script, NOT vendored.
3. **Runtime state stays out of the repo**: envs (7.3G), models (31G), Redis cwd/dump.rdb, service logs.
4. **Single source of truth**: after cutover, services run FROM the repo (`sandbox/`, `distill/`); the old copies are deleted in P6.
5. **History is append-only**: dated progress logs are never rewritten; `MIGRATION.md` (old→new path map) keeps them interpretable.

## 3. Final layout — the repo

```
drkernel-lab/
├── README.md            fresh-machine quickstart: prereqs → setup → smoke test → run
├── CLAUDE.md            canonical agent guidance (repo-relative paths; from 2026-06-04 rewrite)
├── MIGRATION.md         old workspace path → new repo path map (keeps historical logs readable)
├── .gitignore           *.log, dump.rdb, __pycache__/, .pytest_cache/, logs/, distill/report/
├── setup/
│   ├── INSTALL.md                    generalized from archive/transfer_yubaifeng/INSTALL_yubaifeng.md + GB10_NOTES
│   ├── requirements-aarch64.txt      from archive/env-build/req_aarch64.txt (GB10-native)
│   └── drkernel310-requirements.txt  x86/H100 reference (from transfer kit)
├── sandbox/             ← VENDORED KernelGYM-gpu-newstd (minus logs/__pycache__/dump.rdb)
│   ├── PROVENANCE.md    upstream URL + NPU-zip origin + graft description + spec pointers
│   └── (kernelgym/, start_gpu_newstd.sh, …)
├── distill/             ← experiments/dynamic_distill_stage0 wholesale, INTERNALS UNCHANGED
│   │                      (geak/run_set.py imports opus_client.py as parent-dir sibling — moving
│   │                       internals would break imports; we don't)
│   ├── geak/  probe*.py  opus_client.py  serve_opus.py  problems*.jsonl  …
│   ├── results/         committed (4 arms + recovered kernel = the evidence, ~3 MB)
│   ├── progress/        dated experiment logs (append-only)
│   └── report/          on disk, GITIGNORED until regenerated (current numbers retracted)
├── serving/
│   ├── claude-code-server.py   ← from utils/ (the :8001 Opus proxy app)
│   └── qwen/                   ← qwen-serve/ (vLLM serving + bench)
├── rl-baseline/         ← the 8B RL student path (authored bits)
│   ├── python_compat/sitecustomize.py
│   ├── launch_drkernel_8b_rl_baseline_ncu.sh    (paths → script-relative / env-configurable)
│   ├── run_8b_rl_from_8bsft_baseline_ncu.sh
│   ├── patches/ncu_profile.patch  gpu_diagnostics.patch   ← `git diff` from the sync-ncu clone
│   └── setup_kernelgym_ncu.sh    clone -b ncu @ffd55e9 + apply patches (new-machine bootstrap)
├── cluster/             ← spark-cluster/
├── tools/               ← scripts/
└── docs/                ← docs/ (proposal, superpowers specs/plans incl. THIS file) + notes_ncu_sync.md
```

## 4. Final layout — the workspace (runtime station)

```
e84381970/
├── drkernel-lab/                  ★ THE REPO (git; future GitHub push, private)
├── baseline/KernelGYM-upstream-sync-ncu/   :10907 legacy runtime (public clone, stays)
├── envs/  models/  third_party/  logs/  checkpoints/   runtime, untouched
├── run/                           service runtime state (Redis cwd + dump.rdb)
├── archive/                       slim: CLAUDE.md.z84318463-h100-orig + NPU zip (+ relocated stray rdb)
├── tmp/                           empty scratch
├── CLAUDE.md                      THIN: "runtime station" + pointer into repo
└── GB10_NOTES.md                  machine runbook (updated launcher locations)
```

## 5. Migration plan (7 phases, service-safe order)

- **P0 preflight** — confirm no experiments/probes running; `redis-cli SAVE` (the rdb holds the recoverable task/result hashes).
- **P1 skeleton** — `mkdir -p drkernel-lab/{setup,sandbox,distill,serving/qwen,rl-baseline/{python_compat,patches},cluster,tools,docs}`.
- **P2 copies** (AMENDED 2026-06-04 per user: copy-based build — the repo is built entirely from COPIES; **every original stays untouched until P6**, so rollback never requires moving anything back, and running services are not even inode-disturbed):
  - `experiments/dynamic_distill_stage0` → `drkernel-lab/distill`
  - `utils/claude-code-server.py` → `drkernel-lab/serving/`
  - `qwen-serve` → `drkernel-lab/serving/qwen`
  - `spark-cluster` → `drkernel-lab/cluster` · `scripts` → `drkernel-lab/tools` · `docs` → `drkernel-lab/docs`
  - `baseline/python_compat` + 2 launcher .sh → `drkernel-lab/rl-baseline/`
  - `git -C baseline/KernelGYM-upstream-sync-ncu diff` → `rl-baseline/patches/*.patch`
  - `cp -a baseline/KernelGYM-gpu-newstd` → `drkernel-lab/sandbox` (excl. logs/, __pycache__, dump.rdb)
  - absorb `archive/transfer_yubaifeng/{INSTALL_yubaifeng.md,drkernel310-requirements.txt}` + `archive/env-build/req_aarch64.txt` → `setup/`
- **P3 reference fixes** (no symlinks → every reference repaired):
  - `distill/serve_opus.py`: load claude-code-server.py via `__file__`-relative `../serving/` (1 line)
  - `distill/geak/eval_client.py`: `KERNELGYM_URL = os.environ.get("KERNELGYM_URL", "http://127.0.0.1:10908")` (2 lines)
  - `rl-baseline/*.sh`: internal absolute paths → script-relative (`${BASH_SOURCE%/*}`) or env-overridable
  - `sandbox/start_gpu_newstd.sh`: audit for absolute paths to old location
  - repo `CLAUDE.md` (canonical, repo-relative) — adapted from today's workspace rewrite
  - workspace `CLAUDE.md` → thin runtime-station version
  - `GB10_NOTES.md`: update launcher locations
  - **`MIGRATION.md`**: complete old→new path table
  - memory files (`dynamic-distill-stage0`, `drkernel-rl-transfer`, `MEMORY.md` hooks): path updates
  - audit sweep: `grep -rn 'e84381970/\(experiments\|utils\|scripts\|qwen-serve\|spark-cluster\|baseline/python_compat\|baseline/KernelGYM-gpu-newstd\)'` across repo + workspace runbooks → fix all hits (historical progress logs exempt)
- **P4 service cutover** (idle window — nothing running now):
  - stop serve_opus (:8001) → stop :10908 (api + worker) → `redis-cli SHUTDOWN SAVE`
  - `mkdir run/`; move `distill/dump.rdb` → `run/dump.rdb`; move stray `baseline/KernelGYM-upstream-sync-ncu/dump.rdb` → `archive/`
  - start Redis (cwd `run/`) → start :10908 from `drkernel-lab/sandbox/` → start serve_opus from `drkernel-lab/distill/` (effort level: keep xhigh)
- **P5 verification** (all must pass before P6):
  - **vendored-tree identity check**: `diff -r` repo `sandbox/` vs `baseline/KernelGYM-gpu-newstd` (excluding logs/__pycache__/dump.rdb) — must be identical; this is the tree the live :10908 ran from (verified: PYTHONPATH of pids 26587/26675) and carries the newest edits (correctness.py diff-tweak, 06-03 14:37)
  - geak unit tests (14) + rag tests pass from new location
  - `:10908/health` healthy; **smoke eval replay**: submit the recorded `1_Conv2D` winning kernel from `results/geak_conv_probe/` → verdict must be `correct=True, pure=True` (speedup may vary; pass/fail must not)
  - :8001 answers a 1-line completion; `claude -p --effort` flag correct in spawned child
  - Redis: recovery query against a known result hash still returns (rdb survived the move)
  - `git init` + `.gitignore` + initial commit (identity `yubaifeng <eason.claude@zohomailcloud.ca>`, amendable later); `git status` clean
- **P6 deletions** (gated on P5 all-green; this is the only destructive phase):
  - `baseline/KernelGYM-gpu-newstd/` (31M — replaced by repo `sandbox/`, now the live runtime)
  - `archive/env-build/` (90M Miniforge installer + pip logs; req file already absorbed)
  - `archive/scratch/`, `archive/transfer_yubaifeng/` (absorbed), `archive/Triton-Training-kernelgym-sandbox/` extracted dir (the 763K zip stays as provenance)
  - empty shells: `experiments/`, `utils/`
- **P7 wrap-up** — memory index refresh; final workspace-tree audit against §4; progress-log entry.

## 6. Rollback

Until P6 nothing is destroyed: every `mv` is reversible, the sandbox original still exists, and services can be restarted from old paths. After P5 the repo has a git baseline. P6 runs only when P5 is fully green.

## 7. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Import breakage in distill code | internals untouched; 14 unit tests + smoke eval in P5 |
| Missed absolute path somewhere | P3 grep audit across repo + runbooks; historical logs covered by MIGRATION.md |
| rl-baseline launchers can't be live-tested (8B RL never ran here) | `bash -n` syntax check + path audit only; flagged as untested-by-nature in README |
| Redis data loss (recoverable-kernel hashes) | `SHUTDOWN SAVE` + rdb moved with cwd; P5 recovery-query check |
| :10907 legacy stack disturbed | not touched at any phase (its clone, its scripts, GB10_NOTES recipe stay) |

## 8. The three-KernelGYM-trees trap (document in MIGRATION.md + both CLAUDE.md)

This machine holds **three** KernelGYM trees — do not confuse them:

| Tree | Role | Repo treatment |
|---|---|---|
| `baseline/KernelGYM-gpu-newstd` | **New-standard sandbox** (:10908): AST gate `validate_triton_impl.py`, dtype-aware tol, randomized inputs, diff-feedback `correctness.py`. The tree the live server runs from; newest edits. | **Vendored whole** → `sandbox/` (then original deleted in P6) |
| `baseline/KernelGYM-upstream-sync-ncu` | Legacy :10907 runtime (public clone @ffd55e9, NO new standard — lacks `validate_triton_impl.py`) | pin + 2 patches + bootstrap in `rl-baseline/`; clone stays in workspace |
| `third_party/KernelGYM` | H100-transfer artifact / training-data carrier (not a sandbox here) | stays in workspace; INSTALL.md notes the 8B path's data dependency on it |

## 9. Out of scope

Report regeneration (current `report/` stays gitignored until rewritten) · GitHub push (private repo, auth deferred per user) · actually running the 8B RL path.
