# drkernel-lab Workspace Restructure — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform `/home/yubaifeng/e84381970` into a self-contained portable git repo `drkernel-lab/` (continue/reproduce both research efforts on any machine) + a slim runtime station, per spec `docs/superpowers/specs/2026-06-04-drkernel-lab-restructure-design.md`. No symlinks; deletions gated behind verification.

**Architecture:** 7 phases (P0 preflight → P1 skeleton → P2 **copies** → P3 fixes/docs → P4 service cutover → P5 verification → P6 gated deletions → P7 wrap-up) mapped to Tasks 0–10 below. **Copy-based build: the repo is constructed entirely from COPIES; every original stays in place untouched until Task 9.** Rollback at any point before Task 9 = restart services from the old paths (originals are pristine). All Task-3/4 edits target the REPO copies only. Git history starts at Task 8.

**Tech stack:** bash + Python 3.10 (`/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10`), rsync, git, redis-cli.

---

## ⚠️ Execution environment rules (violating these has burned hours before)

1. **`$PY` is always** `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10`. `$RCLI` = `/home/yubaifeng/e84381970/envs/drkernel310/bin/redis-cli`. Never rely on PATH/conda.
2. **Never combine `kill`/`pkill` with `setsid` launches in one Bash command** (sandbox exit-144 guard). Kill = its own bare command; launch = separate command.
3. **No foreground `sleep`** in commands you run (exit 144). Launch long scripts detached (`setsid nohup … & disown`), poll with separate commands.
4. **`pgrep -f` self-matches.** Discover pids with `ps -eo pid,args | grep '<pattern>' | grep -v grep`.
5. **Stale-code trap:** running processes don't see file edits. Every service whose source moves/changes gets restarted in Task 6, then verified.
6. **All workspace paths below are relative to `/home/yubaifeng/e84381970`** unless absolute. `cd /home/yubaifeng/e84381970` first.
7. **This plan file gets COPIED into the repo in Task 2** (docs/ → drkernel-lab/docs/), and the workspace original is deleted in Task 9. From Task 2 onward, **check boxes / edit ONLY the repo copy**: `drkernel-lab/docs/superpowers/plans/2026-06-04-drkernel-lab-restructure.md`.

---

### Task 0: Preflight (P0)

**Files:** none (checks only)

- [ ] **Step 0.1: Confirm nothing experiment-like is running**

Run: `ps -eo pid,args | grep -E 'run_set.py|probe.*\.py|claude -p' | grep -v grep || echo IDLE`
Expected: `IDLE` (no GEAK drivers, no probes, no in-flight claude). If anything is running, STOP and ask the user.

- [ ] **Step 0.2: Record live service pids (needed for Task 6 stops)**

Run: `ps -eo pid,args | grep -E 'redis-server|kernelgym.server.api.server|kernelgym.worker.single_worker|serve_opus.py' | grep -v grep | grep -v 'bash -c'`
Expected: 4 lines — redis-server (:6379), api server, worker, serve_opus. Note all 4 pids.

- [ ] **Step 0.3: Snapshot Redis (it holds the recoverable kernel/verdict hashes)**

Run: `/home/yubaifeng/e84381970/envs/drkernel310/bin/redis-cli -p 6379 save`
Expected: `OK`. The rdb lands in the redis process cwd (the experiments dir — it moves with the dir in Task 2; relocated to `run/` in Task 6).

- [ ] **Step 0.4: Sanity — :10908 healthy before we start**

Run: `curl -s -m 5 http://127.0.0.1:10908/health | head -c 80`
Expected: `{"status":"healthy",...`

---

### Task 1: Repo skeleton (P1)

**Files:** Create directories only.

- [ ] **Step 1.1:**

```bash
cd /home/yubaifeng/e84381970
mkdir -p drkernel-lab/setup drkernel-lab/sandbox drkernel-lab/serving \
         drkernel-lab/rl-baseline/patches drkernel-lab/run_placeholder_no  # (placeholder line — do NOT create run/ inside repo)
rmdir drkernel-lab/run_placeholder_no
ls drkernel-lab
```
Expected: `rl-baseline  sandbox  serving  setup`
(`distill/`, `cluster/`, `tools/`, `docs/`, `serving/qwen` are created by the `mv`s in Task 2.)

---

### Task 2: Copies (build the repo from copies; originals untouched until Task 9) + patch extraction (P2)

**Files:** copies listed below; Create: `drkernel-lab/rl-baseline/patches/{ncu_profile,gpu_diagnostics}.patch`

- [ ] **Step 2.1: COPY authored trees into the repo** (running services are completely undisturbed — they still execute from the originals until Task 6)

```bash
cd /home/yubaifeng/e84381970
rsync -a --exclude='dump.rdb' experiments/dynamic_distill_stage0/ drkernel-lab/distill/
cp -a  utils/claude-code-server.py    drkernel-lab/serving/
rsync -a qwen-serve/                  drkernel-lab/serving/qwen/
rsync -a spark-cluster/               drkernel-lab/cluster/
rsync -a scripts/                     drkernel-lab/tools/
rsync -a docs/                        drkernel-lab/docs/
rsync -a baseline/python_compat/      drkernel-lab/rl-baseline/python_compat/
cp -a  baseline/launch_drkernel_8b_rl_baseline_ncu.sh baseline/run_8b_rl_from_8bsft_baseline_ncu.sh drkernel-lab/rl-baseline/
```
(`dump.rdb` is excluded — it belongs to the live Redis and is relocated from the ORIGINAL location in Step 6.4.)

- [ ] **Step 2.2: Verify the copies (and that originals are intact)**

Run: `ls drkernel-lab; ls experiments/dynamic_distill_stage0 | head -3; ls utils qwen-serve >/dev/null && echo ORIGINALS-INTACT`
Expected: repo shows `cluster distill docs rl-baseline sandbox serving setup tools`; `ORIGINALS-INTACT` (every source dir still in place).

- [ ] **Step 2.3: Extract the 2 local patches from the legacy clone**

```bash
cd /home/yubaifeng/e84381970
git -C baseline/KernelGYM-upstream-sync-ncu diff -- kernelgym/toolkit/kernelbench/ncu_profile.py  > drkernel-lab/rl-baseline/patches/ncu_profile.patch
git -C baseline/KernelGYM-upstream-sync-ncu diff -- kernelgym/utils/gpu_diagnostics.py            > drkernel-lab/rl-baseline/patches/gpu_diagnostics.patch
wc -l drkernel-lab/rl-baseline/patches/*.patch
```
Expected: both patches non-empty (>0 lines).

- [ ] **Step 2.4: Vendor the new-standard sandbox (COPY — original stays until Task 9)**

```bash
cd /home/yubaifeng/e84381970
rsync -a --exclude='logs/' --exclude='__pycache__/' --exclude='.pytest_cache/' --exclude='dump.rdb' \
  baseline/KernelGYM-gpu-newstd/ drkernel-lab/sandbox/
du -sh drkernel-lab/sandbox
```
Expected: ~14M.

- [ ] **Step 2.5: Absorb the reproduction artifacts into setup/ (copies; archive originals stay until Task 9)**

```bash
cd /home/yubaifeng/e84381970
cp -a archive/transfer_yubaifeng/INSTALL_yubaifeng.md           drkernel-lab/setup/INSTALL.md
cp -a archive/transfer_yubaifeng/drkernel310-requirements.txt   drkernel-lab/setup/
cp -a archive/env-build/req_aarch64.txt                         drkernel-lab/setup/requirements-aarch64.txt
ls drkernel-lab/setup
```
Expected: `INSTALL.md  drkernel310-requirements.txt  requirements-aarch64.txt`

---

### Task 3: Code fixes (P3, code half)

**Files:**
- Modify: `drkernel-lab/distill/serve_opus.py:20` (+docstring 11-13)
- Modify: `drkernel-lab/distill/geak/eval_client.py:2-3`
- Modify: `drkernel-lab/sandbox/start_gpu_newstd.sh:8-9`
- Modify: `drkernel-lab/rl-baseline/launch_drkernel_8b_rl_baseline_ncu.sh:4,7`
- Modify: `drkernel-lab/rl-baseline/run_8b_rl_from_8bsft_baseline_ncu.sh:4,7`

- [ ] **Step 3.1: serve_opus.py — `__file__`-relative server path**

Replace line 20 `SERVER_PATH = "/home/yubaifeng/e84381970/utils/claude-code-server.py"` with:

```python
# claude-code-server.py lives in the sibling serving/ component of this repo
SERVER_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "serving", "claude-code-server.py"))
```
Also update the docstring example path (lines 11–13) to `/home/yubaifeng/e84381970/drkernel-lab/distill/serve_opus.py`.

- [ ] **Step 3.2: Verify it resolves**

Run: `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -c "import re,os; src=open('/home/yubaifeng/e84381970/drkernel-lab/distill/serve_opus.py').read(); ns={'os':os}; exec(re.search(r'SERVER_PATH = .*?\)\)', src, re.S).group(0).replace('__file__', repr('/home/yubaifeng/e84381970/drkernel-lab/distill/serve_opus.py')), ns); print(ns['SERVER_PATH']); assert os.path.exists(ns['SERVER_PATH'])"`
Expected: prints `/home/yubaifeng/e84381970/drkernel-lab/serving/claude-code-server.py`, no AssertionError.

- [ ] **Step 3.3: eval_client.py — env-configurable sandbox URL**

Replace lines 2–3:
```python
import json, urllib.request
KERNELGYM_URL = "http://127.0.0.1:10908"
```
with:
```python
import json, os, urllib.request
KERNELGYM_URL = os.environ.get("KERNELGYM_URL", "http://127.0.0.1:10908")
```

- [ ] **Step 3.4: start_gpu_newstd.sh — script-relative CLONE, env-overridable PY**

Replace lines 8–9:
```bash
CLONE="/home/yubaifeng/e84381970/baseline/KernelGYM-gpu-newstd"
PY="/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10"
```
with:
```bash
CLONE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DRKERNEL_PY:-/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10}"
```

- [ ] **Step 3.5: both rl-baseline launchers — env-overridable ROOT, script-relative compat**

In BOTH `launch_drkernel_8b_rl_baseline_ncu.sh` and `run_8b_rl_from_8bsft_baseline_ncu.sh`, replace line 4 `ROOT_DIR="/home/yubaifeng/e84381970"` with:
```bash
ROOT_DIR="${DRKERNEL_ROOT:-/home/yubaifeng/e84381970}"
```
and line 7 `COMPAT_DIR="${ROOT_DIR}/baseline/python_compat"` with:
```bash
COMPAT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/python_compat"
```

- [ ] **Step 3.6: Syntax-check all three shell scripts**

Run: `for f in drkernel-lab/sandbox/start_gpu_newstd.sh drkernel-lab/rl-baseline/*.sh; do bash -n "$f" && echo "OK $f"; done`
Expected: three `OK` lines. (The launchers cannot be live-tested — 8B RL has never run on this box; `bash -n` + path audit is the agreed bar.)

---

### Task 4: New repo documents (P3, docs half)

**Files (all Create unless noted):**
- `drkernel-lab/.gitignore`
- `drkernel-lab/MIGRATION.md`
- `drkernel-lab/README.md`
- `drkernel-lab/sandbox/PROVENANCE.md`
- `drkernel-lab/rl-baseline/setup_kernelgym_ncu.sh`
- `drkernel-lab/CLAUDE.md` (adapted copy), Modify: workspace `CLAUDE.md` (thin), Modify: `drkernel-lab/setup/INSTALL.md` (prepend), Modify: `GB10_NOTES.md` (launcher pointer)

- [ ] **Step 4.1: `.gitignore`**

```gitignore
__pycache__/
.pytest_cache/
*.log
dump.rdb
logs/
nohup.out
# report/ holds RETRACTED pre-correction numbers; regenerate before committing (spec §3)
distill/report/
```

- [ ] **Step 4.2: `MIGRATION.md`** (full content)

```markdown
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
| baseline/KernelGYM-gpu-newstd/             | drkernel-lab/sandbox/   (original deleted after cutover) |
| archive/transfer_yubaifeng/INSTALL_yubaifeng.md | drkernel-lab/setup/INSTALL.md |
| (redis cwd) experiments/.../dump.rdb       | run/dump.rdb |

## The three KernelGYM trees (do not confuse)

| Tree | Role |
|---|---|
| drkernel-lab/sandbox/ (was baseline/KernelGYM-gpu-newstd) | NEW-standard eval sandbox (:10908): AST gate validate_triton_impl.py, dtype-aware tol, randomized inputs, diff-feedback correctness.py |
| baseline/KernelGYM-upstream-sync-ncu (workspace, stays)   | LEGACY :10907 runtime — public clone @ ffd55e9; repo carries pin+patches in rl-baseline/ |
| third_party/KernelGYM (workspace, stays)                  | H100-transfer data carrier (training parquet), NOT a sandbox |
```

- [ ] **Step 4.3: `README.md`** (full content)

```markdown
# drkernel-lab

Self-contained lab for two related efforts on CUDA/Triton kernel generation:

1. **`distill/`** — Dynamic-distillation Stage-0: an Opus-as-teacher GEAK-style loop
   (generate → evaluate → rich-reflect → optimize, + RAG templates) measured against a
   strict pure-Triton standard. Headline: **conv strict-pass 0/4 → 4/4 with no training**
   (xhigh effort + conv template; 3 of 4 beat cuDNN; verified non-hacked — see
   `distill/results/geak_conv_probe_xhigh/hack_probe/REPORT.md`).
2. **`rl-baseline/`** — the 8B RL student path (launchers + compat shim + pinned legacy
   sandbox bootstrap). Untested on this repo's host; preserved for the V2 distillation step.

| Component | What |
|---|---|
| `sandbox/`   | Vendored KernelGYM **new-standard** eval server (:10908). `bash sandbox/start_gpu_newstd.sh` |
| `distill/`   | Experiment harness, problem sets, **results/ (the evidence)**, progress/ logs |
| `serving/`   | `claude-code-server.py` (OpenAI-compatible Opus proxy, :8001) + `qwen/` vLLM serving |
| `rl-baseline/` | 8B RL launchers, `python_compat/`, legacy-sandbox pin+patches+bootstrap |
| `setup/`     | INSTALL + per-arch requirements |
| `cluster/`   | multi-node (DGX Spark) interconnect runbook |
| `tools/`     | misc analysis tools |
| `docs/`      | proposal, specs, plans, notes |

## Quickstart on a fresh machine

Prereqs: NVIDIA GPU, CUDA-capable PyTorch + Triton (see `setup/`), `claude` CLI authenticated,
~10 GB disk. Read `setup/INSTALL.md`.

1. Python env: install from `setup/requirements-aarch64.txt` (GB10/aarch64) or
   `setup/drkernel310-requirements.txt` (x86 reference). Env must provide `redis-server`/`redis-cli`.
2. Redis: `redis-server --port 6379 --daemonize yes --dir <state-dir>`
3. Eval sandbox: `bash sandbox/start_gpu_newstd.sh` → `curl http://127.0.0.1:10908/health`
4. Opus proxy: `cd <scratch> && env -u CLAUDE_EFFORT OPUS_EFFORT=xhigh OPUS_HOST=127.0.0.1 OPUS_PORT=8001 \
     setsid nohup python3.10 <repo>/distill/serve_opus.py >> serve_opus.log 2>&1 & disown`
5. Smoke test (no GPU needed): `cd distill && python3.10 -m pytest geak/tests -q`
6. Run a probe: `OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus python3.10 distill/geak/run_set.py \
     --problems distill/problems_conv_probe.jsonl --limit 4 --out-dir results/<name>`

Monitor: `python3.10 distill/geak/show.py` · Eval verdicts also persist in Redis
(`kernelgym_newstd:{task,result}:<task_id>` hashes — lost outputs are recoverable).

## Honest-numbers note

`distill/report/` is gitignored: it predates the strict-standard correction (old "100/100" claims
were retracted — see `distill/progress/2026-06-03.md` §9–§11). Regenerate before publishing.
See `MIGRATION.md` for pre-2026-06-04 path translation.
```

- [ ] **Step 4.4: `sandbox/PROVENANCE.md`**

```markdown
# Provenance

This tree is a working CUDA port of the **new KernelGYM evaluation standard**:
- Base: clone of the GB10 KernelGYM deployment (upstream lineage: https://github.com/brucexi999/KernelGYM)
- Grafted (2026-06-02) from the NPU build `Triton-Training-kernelgym-sandbox.zip`
  (kept at workspace `archive/`): `kernelgym/toolkit/kernelbench/{correctness,profiling,timing,
  pipeline,triton_detect,validate_triton_impl}.py` — dtype-aware tolerance, static AST
  reward-hacking gate, randomized per-trial inputs, profiler timing.
- Local additions: `correctness.py` numerical-diff feedback (`outputs_diff` → metadata.diff,
  2026-06-03, for the GEAK reflector); `start_gpu_newstd.sh`.
- Design/spec: `../docs/superpowers/specs/2026-06-02-kernelgym-gpu-newstd-and-rerun-design.md`
- Known gate gaps (next rev): `../distill/results/geak_conv_probe_xhigh/hack_probe/REPORT.md`
  ("Gate note" — Rule-B wrapper scanning).
Not a git repo of its own; versioned as part of drkernel-lab.
```

- [ ] **Step 4.5: `rl-baseline/setup_kernelgym_ncu.sh`**

```bash
#!/usr/bin/env bash
# Rebuild the LEGACY (:10907) NCU KernelGYM on a fresh machine: public clone @ pinned ref + local patches.
set -euo pipefail
DEST="${1:?usage: setup_kernelgym_ncu.sh <dest-dir>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
git clone -b ncu https://github.com/brucexi999/KernelGYM.git "$DEST"
git -C "$DEST" checkout ffd55e9
git -C "$DEST" apply "$HERE/patches/ncu_profile.patch" "$HERE/patches/gpu_diagnostics.patch"
echo "KernelGYM ncu @ ffd55e9 + 2 local patches ready at $DEST"
```
Then: `chmod +x drkernel-lab/rl-baseline/setup_kernelgym_ncu.sh && bash -n drkernel-lab/rl-baseline/setup_kernelgym_ncu.sh && echo OK`
Expected: `OK`.

- [ ] **Step 4.6: repo `CLAUDE.md`** — copy workspace `CLAUDE.md` → `drkernel-lab/CLAUDE.md`, then apply this path/content mapping throughout:
  - `experiments/dynamic_distill_stage0` → `distill` · `baseline/KernelGYM-gpu-newstd/start_gpu_newstd.sh` → `sandbox/start_gpu_newstd.sh` · `utils/claude-code-server.py` → `serving/claude-code-server.py` · `$EXP=` → `<repo>/distill` · `scripts/watch_critic_score_mean.py` → `tools/watch_critic_score_mean.py`
  - Replace the Layout table with the repo component table from Step 4.3's README (plus rows for workspace-external runtime: `envs/`, `models/`, `baseline/KernelGYM-upstream-sync-ncu`, `third_party/`, `run/` — marked "workspace, not in repo").
  - Add one line under "What this workspace is": `Restructured 2026-06-04 into the self-contained repo drkernel-lab/ — see MIGRATION.md for old-path translation.`
  - Keep ALL seven "Things that will bite you" items verbatim, plus append item 8: `Three KernelGYM trees exist — see MIGRATION.md table before touching any of them.`

- [ ] **Step 4.7: workspace `CLAUDE.md`** — overwrite with this THIN version (full content):

```markdown
# CLAUDE.md

`/home/yubaifeng/e84381970` is a **runtime station** on a DGX Spark GB10 (aarch64, sm_121,
121.7 GB unified memory). All authored work lives in the self-contained repo **`drkernel-lab/`**
— read **`drkernel-lab/CLAUDE.md`** for everything (layout, services, gotchas, commands), and
`drkernel-lab/MIGRATION.md` if you hit a pre-2026-06-04 path.

What remains OUTSIDE the repo (runtime, referenced by absolute paths — do not move):

| Path | Role |
|---|---|
| `envs/drkernel310/` | the Python env everything runs from (`bin/python3.10`, `bin/redis-*`) |
| `models/` (31G) | model weights |
| `baseline/KernelGYM-upstream-sync-ncu/` | LEGACY :10907 KernelGYM (public clone @ffd55e9; repo has pin+patches in `rl-baseline/`) |
| `third_party/` | H100-transfer data carrier (8B training parquet) — NOT a sandbox |
| `run/` | service state (Redis cwd + dump.rdb — holds recoverable eval hashes) |
| `logs/`, `checkpoints/` | 8B RL artifact stores |
| `archive/` | provenance only (old H100 CLAUDE.md, NPU sandbox zip) |

Live services: Redis :6379 (start with `--dir /home/yubaifeng/e84381970/run`) ·
KernelGYM new-standard :10908 (`bash drkernel-lab/sandbox/start_gpu_newstd.sh`) ·
Opus proxy :8001 (`drkernel-lab/distill/serve_opus.py`) · `qwen` docker :8000 — **mutually
exclusive with experiments** (95 GB of unified memory → global OOM): `sg docker -c "docker stop qwen"` first.

GB10 machine runbook: `GB10_NOTES.md`.
```

- [ ] **Step 4.8: `setup/INSTALL.md`** — prepend this section above the original transfer-kit text:

```markdown
# Setup (drkernel-lab)

> 2026-06-04: this file began as the H100→GB10 transfer runbook (kept below, historical paths
> and all). For a fresh machine, follow the README quickstart + the notes here; translate any
> old path via ../MIGRATION.md.

- Python: 3.10. aarch64/GB10: `requirements-aarch64.txt` (built natively — pip-freeze restore
  from x86 does NOT work cross-arch). x86/H100 reference: `drkernel310-requirements.txt`.
- The env must provide `redis-server`/`redis-cli` (pip `redis-server` wheel or system install).
- GPU notes (GB10/sm_121): torch warns "capability 12.0 max" — harmless. torch.profiler
  per-kernel attribution is flaky; CUDA-event timing (what speedup uses) is sound.
- `claude` CLI must be installed + authenticated (the Opus teacher rides through it).
- Legacy :10907 sandbox (only needed for the 8B RL path): `../rl-baseline/setup_kernelgym_ncu.sh <dest>`.
- 8B RL data/model paths (workspace-external): see `../rl-baseline/*.sh` headers — `models/`,
  `third_party/KernelGYM/drkernel/data/`, override root via `DRKERNEL_ROOT`.

---
(original transfer runbook follows)
```

- [ ] **Step 4.9: `GB10_NOTES.md`** — find the lines referencing the 8B launchers / python_compat (grep `launch_drkernel|python_compat|watch_critic` in it) and update those paths to `drkernel-lab/rl-baseline/` / `drkernel-lab/tools/`. If no matches, no-op.

---

### Task 5: Reference audit sweep (P3 gate)

- [ ] **Step 5.1: No live references to old paths anywhere outside historical logs**

Run:
```bash
cd /home/yubaifeng/e84381970
grep -rn --include='*.py' --include='*.sh' --include='*.md' --include='*.json' \
  -E 'e84381970/(experiments|utils|qwen-serve|spark-cluster|baseline/python_compat|baseline/KernelGYM-gpu-newstd)|e84381970/scripts/|e84381970/docs/' \
  drkernel-lab CLAUDE.md GB10_NOTES.md 2>/dev/null \
  | grep -v 'drkernel-lab/distill/progress/' | grep -v 'drkernel-lab/docs/superpowers/' \
  | grep -v 'MIGRATION.md' | grep -v 'results/' | grep -v 'hack_probe' || echo CLEAN
```
Expected: `CLEAN`. (Exemptions: append-only progress logs, historical specs/plans, MIGRATION.md itself, result transcripts.) Fix any other hit before proceeding.

---

### Task 6: Service cutover (P4)

- [ ] **Step 6.1: Stop serve_opus** — discover pid: `ps -eo pid,args | grep 'serve_opus.py' | grep -v grep | grep -v 'bash -c'`. Then (own command): `kill <pid>`

- [ ] **Step 6.2: Stop :10908** — discover: `ps -eo pid,args | grep -E 'kernelgym.server.api.server|kernelgym.worker.single_worker' | grep -v grep`. Then: `kill <api_pid> <worker_pid>`

- [ ] **Step 6.3: Stop Redis with a save**

Run: `/home/yubaifeng/e84381970/envs/drkernel310/bin/redis-cli -p 6379 shutdown save; sg docker -c "true" >/dev/null 2>&1; ps -eo pid,args | grep redis-server | grep -v grep || echo REDIS-STOPPED`
Expected: `REDIS-STOPPED` (the shutdown itself prints nothing / closes the connection).

- [ ] **Step 6.4: Relocate the service state**

```bash
cd /home/yubaifeng/e84381970
mkdir -p run
mv experiments/dynamic_distill_stage0/dump.rdb run/dump.rdb
mv baseline/KernelGYM-upstream-sync-ncu/dump.rdb archive/dump.rdb.sync-ncu-stray 2>/dev/null || true
ls -la run/
```
Expected: `run/dump.rdb` exists (~hundreds of KB). (It comes from the ORIGINAL distill location — the repo copy excluded it in Step 2.1.)

- [ ] **Step 6.5: Start Redis from `run/`**

Run: `/home/yubaifeng/e84381970/envs/drkernel310/bin/redis-server --port 6379 --daemonize yes --dir /home/yubaifeng/e84381970/run`
Then verify: `/home/yubaifeng/e84381970/envs/drkernel310/bin/redis-cli -p 6379 ping` → `PONG`

- [ ] **Step 6.6: Start :10908 from the REPO sandbox** (detached — the script contains `sleep` loops; never run it foreground)

Run: `setsid nohup bash /home/yubaifeng/e84381970/drkernel-lab/sandbox/start_gpu_newstd.sh > /home/yubaifeng/e84381970/run/sandbox_boot.log 2>&1 & disown; echo launched`
Then poll (separate command, repeat if needed): `curl -s -m 5 http://127.0.0.1:10908/health | head -c 60; ps -eo pid,args | grep single_worker | grep -v grep | head -1`
Expected: `{"status":"healthy"...` + a worker whose `args` show it; confirm `tr '\0' '\n' < /proc/<worker_pid>/environ | grep PYTHONPATH` → `PYTHONPATH=/home/yubaifeng/e84381970/drkernel-lab/sandbox`.

- [ ] **Step 6.7: Start serve_opus from the repo (keep xhigh)**

Run: `PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10; mkdir -p /tmp/opus_server_scratch; ( cd /tmp/opus_server_scratch && env -u CLAUDE_EFFORT OPUS_EFFORT=xhigh OPUS_HOST=127.0.0.1 OPUS_PORT=8001 setsid nohup "$PY" /home/yubaifeng/e84381970/drkernel-lab/distill/serve_opus.py >> /home/yubaifeng/e84381970/drkernel-lab/distill/serve_opus.log 2>&1 & disown ); echo launched`
Then verify: `ss -ltn | grep :8001` and the banner: `tail -n 1 /home/yubaifeng/e84381970/drkernel-lab/distill/serve_opus.log`
Expected: listening; banner shows `serving /home/yubaifeng/e84381970/drkernel-lab/serving/claude-code-server.py` (proves Step 3.1 took effect).

---

### Task 7: Verification suite (P5 — ALL must pass before Task 9)

- [ ] **Step 7.1: Vendored-tree identity**

Run: `diff -r -x logs -x '__pycache__' -x dump.rdb -x .pytest_cache /home/yubaifeng/e84381970/baseline/KernelGYM-gpu-newstd /home/yubaifeng/e84381970/drkernel-lab/sandbox && echo IDENTICAL`
Expected: `IDENTICAL` (only Step 3.4's start_gpu_newstd.sh differs → diff reports it; THAT ONE FILE is the only allowed difference. If diff prints exactly the start_gpu_newstd.sh hunk and nothing else, treat as PASS.)

- [ ] **Step 7.2: Unit tests from the new location**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab/distill && /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest geak/tests -q`
Expected: all pass, 0 failures (≈15 tests).

- [ ] **Step 7.3: Smoke eval replay (the recorded 1.73× kernel must still strict-pass)**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab/distill && /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 - <<'PY'
import json, sys
sys.path.insert(0, ".")
from geak.eval_client import evaluate
probs={json.loads(l)["name"]: json.loads(l) for l in open("problems_conv_probe.jsonl")}
rec=[json.loads(l) for l in open("results/geak_conv_probe/results.jsonl") if '"1_Conv2D_ReLU_BiasAdd"' in l][0]
p=probs["1_Conv2D_ReLU_BiasAdd"]
v=evaluate(p["reference_code"], rec["best"]["kernel_code"], "restructure_smoke_1conv2d", p.get("entry_point","Model"))
print("correct:",v["correct"],"pure:",v["ast_compliant"],"speedup:",v["speedup"])
assert v["correct"] and v["ast_compliant"], "SMOKE EVAL FAILED"
print("SMOKE-PASS")
PY
```
Expected: `SMOKE-PASS` (speedup value may vary; pass/fail must not). Takes a few minutes (compile + 100 perf trials + ref timing).

- [ ] **Step 7.4: Redis recovery survived the move**

Run: `/home/yubaifeng/e84381970/envs/drkernel310/bin/redis-cli -p 6379 hget 'kernelgym_newstd:result:100_ConvTranspose3d_Clamp_Min_Divide_c2_0af294f9' result | head -c 60`
Expected: non-empty JSON beginning `{"task_id": "100_ConvTranspose3d...`.

- [ ] **Step 7.5: Opus proxy round-trip (one trivial call)**

Run: `curl -s -m 300 http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"opus","messages":[{"role":"user","content":"Reply with exactly: ok"}]}' | head -c 300`
Expected: JSON with `"choices"` containing `ok`-ish content (xhigh may think ~a minute; -m 300 covers it).

---

### Task 8: Git baseline (P5 tail)

- [ ] **Step 8.1: init + identity (local, amendable)**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git init -b main
git config user.name "yubaifeng"
git config user.email "eason.claude@zohomailcloud.ca"
```

- [ ] **Step 8.2: stage + ignore sanity**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add -A
git status --porcelain | grep -E '\.log$|dump\.rdb|__pycache__|/report/' || echo IGNORES-OK
git count-objects -vH | grep size-pack
```
Expected: `IGNORES-OK`; staged size sane (≈20–25 MB).

- [ ] **Step 8.3: first commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git commit -m "Initial commit: drkernel-lab — self-contained Opus-teacher distillation lab

- distill/: GEAK loop + harness + problem sets + results (conv strict 0/4 -> 4/4, xhigh; hack-probe verified) + progress logs
- sandbox/: vendored KernelGYM new-standard eval server (:10908) incl. AST gate + diff feedback
- serving/: Opus proxy (claude-code-server) + qwen vLLM serving
- rl-baseline/: 8B RL launchers + python_compat + legacy-sandbox pin/patches/bootstrap
- setup/, cluster/, tools/, docs/, MIGRATION.md

Restructured per docs/superpowers/specs/2026-06-04-drkernel-lab-restructure-design.md
Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
git log --oneline
```
Expected: 1 commit on `main`.

---

### Task 9: Gated deletions (P6 — ONLY if every Task 7 box is checked PASS)

- [ ] **Step 9.1: Re-affirm the gate** — manually confirm 7.1–7.5 all passed. If ANY failed: STOP, do not delete, report to user.

- [ ] **Step 9.2: Delete the now-superseded ORIGINALS (the repo copies are verified canonical) + absorbed archive items**

```bash
cd /home/yubaifeng/e84381970
# originals of everything copied into the repo in Task 2:
rm -rf experiments utils qwen-serve spark-cluster scripts docs
rm -rf baseline/python_compat
rm -f  baseline/launch_drkernel_8b_rl_baseline_ncu.sh baseline/run_8b_rl_from_8bsft_baseline_ncu.sh
rm -rf baseline/KernelGYM-gpu-newstd
# absorbed/archived provenance:
rm -rf archive/env-build archive/scratch archive/transfer_yubaifeng archive/Triton-Training-kernelgym-sandbox
ls; echo ---; ls baseline archive
```
Expected: top level = `CLAUDE.md GB10_NOTES.md archive baseline checkpoints drkernel-lab envs logs models run third_party tmp`; `baseline/` = `KernelGYM-upstream-sync-ncu` only; `archive/` = `CLAUDE.md.z84318463-h100-orig  Triton-Training-kernelgym-sandbox.zip  dump.rdb.sync-ncu-stray`.

---

### Task 10: Wrap-up (P7)

- [ ] **Step 10.1: Memory path updates** (operational pointers must match the new layout)

```bash
M=/home/yubaifeng/.claude/projects/-home-yubaifeng-e84381970/memory
sed -i 's|experiments/dynamic_distill_stage0|drkernel-lab/distill|g; s|baseline/KernelGYM-gpu-newstd|drkernel-lab/sandbox|g; s|utils/claude-code-server.py|drkernel-lab/serving/claude-code-server.py|g' "$M/dynamic-distill-stage0.md"
sed -i 's|`archive/transfer_yubaifeng/INSTALL_yubaifeng.md` (moved to archive/ 2026-06-04)|`drkernel-lab/setup/INSTALL.md` (absorbed into repo 2026-06-04)|' "$M/drkernel-rl-transfer.md"
grep -c 'drkernel-lab' "$M/dynamic-distill-stage0.md"
```
Expected: count > 0. Then append one line to `$M/dynamic-distill-stage0.md`:
`**(2026-06-04) Workspace restructured into self-contained repo \`drkernel-lab/\`** (git, private-push pending) — old paths translate via \`drkernel-lab/MIGRATION.md\`; services now run FROM the repo (sandbox/:10908, distill/serve_opus:8001, Redis dir=run/).`
And update the MEMORY.md index hook for dynamic-distill-stage0 to mention `drkernel-lab`.

- [ ] **Step 10.2: Progress-log entry** — append to `drkernel-lab/distill/progress/2026-06-04.md`:

```markdown
## 4. Workspace restructured → self-contained repo `drkernel-lab/`

Per spec `../../docs/superpowers/specs/2026-06-04-drkernel-lab-restructure-design.md` (now in-repo).
This experiment dir is now `drkernel-lab/distill/`. Old-path translation: `../../MIGRATION.md`.
Services cut over and verified (sandbox identity diff, 15 unit tests, smoke eval replay of the
1.73× kernel = strict-pass, Redis recovery intact, :8001 round-trip). Old sandbox copy +
absorbed archive items deleted post-verification. Git history starts today (initial commit on main).
```

- [ ] **Step 10.3: Final tree audit + commit the wrap-up edits**

```bash
cd /home/yubaifeng/e84381970 && ls
# Expected exactly: CLAUDE.md GB10_NOTES.md archive baseline checkpoints drkernel-lab envs logs models run third_party tmp (+.claude)
cd drkernel-lab && git add -A && git commit -m "docs: post-restructure wrap-up (progress log, migration notes)
Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Self-review (done at write time)

- **Spec coverage:** P0→Task0, P1→Task1, P2→Task2, P3→Tasks3-5, P4→Task6, P5→Tasks7-8, P6→Task9, P7→Task10; spec §8 three-trees table → MIGRATION.md (4.2) + thin CLAUDE.md (4.7) + repo CLAUDE.md item 8 (4.6). ✓
- **No placeholders:** every created file has full content; every edit shows exact before/after; every command has expected output. ✓
- **Consistency:** `run/` dir used by 6.4/6.5/4.7; KERNELGYM_URL env (3.3) matches README; sandbox identity diff (7.1) exempts exactly the one file edited in 3.4. ✓
- **Known acceptable deviations:** rl-baseline launchers verified by `bash -n` only (spec §7 risk table); report/ kept out of git (spec §3).
