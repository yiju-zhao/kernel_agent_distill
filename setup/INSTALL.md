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

# NCU RL stack — install on yubaifeng@<your-host>:/home/yubaifeng/e84381970

Adapted from `notes_ncu_sync.md` § "Transferring to another server" for:

| | Source (where this kit was built) | Target (your box) |
|---|---|---|
| Root | `/home/ubuntu/z84318463` | `/home/yubaifeng/e84381970` |
| User | `ubuntu` | `yubaifeng` |
| Host | `sines-2-daal-node-04` (`10.0.12.206`) | your local machine |

**Transport model: you PULL from the source.** Run every command below
**on your own machine** (`yubaifeng@<your-host>`). Code comes from GitHub
(`ncu` branch); the large artifacts (env / model / data) are pulled from the
source server over SSH; the Python env is **rebuilt from pip freeze**.

Set these once in your shell on the target box:

```bash
export ROOT=/home/yubaifeng/e84381970
export SRC=ubuntu@10.0.12.206          # source server — adjust to whatever address you SSH into
export SRCROOT=/home/ubuntu/z84318463  # source workspace root (do not change)
```

> Sanity check first: `ssh "$SRC" hostname` should print `sines-2-daal-node-04`.
> If `10.0.12.206` isn't reachable from your network, use the address you
> normally SSH into; the host advertises several interfaces.

---

## ⚠️ Deltas vs the original runbook (read these)

1. **`ncu_profile.py:57` is hard-coded to the source root** and has **no env
   override**. The original runbook does NOT mention this. After cloning you
   **must** patch it (Step 4b) or every NCU profile call silently fails and
   `metadata.ncu_error` fills up — training still runs but you get zero
   `ncu_summary` blobs.
2. **Branch `ncu` = first-turn-only NCU** (HEAD `ffd55e9`). The source server's
   working copy is actually on a different branch (`all-turn`) that profiles
   every non-final turn. This runbook follows the original and pins `ncu`
   (first-turn-only). If you specifically want all-turn behavior, tell me.
3. **Env rebuilt from pip freeze** (your choice). The pinned set includes one
   editable VCS install — `verl @ git+https://github.com/verl-project/verl.git@c780fc34…`
   — which `pip install -r` fetches from GitHub. Needs network + a working
   compiler toolchain at build time. Everything else is a normal wheel/pin.
4. The pre-adapted `launch_*`/`run_*` scripts, `sitecustomize.py`, and
   `drkernel310-requirements.txt` already live in
   `"$SRC":"$SRCROOT"/transfer_yubaifeng/` with `ROOT_DIR` already set to
   `/home/yubaifeng/e84381970` — pull those instead of hand-editing.

---

## 1. System prerequisites (install on your box FIRST)

| Item | Required | Check |
|---|---|---|
| NVIDIA driver | ≥ 570.x | `nvidia-smi` |
| CUDA 12.9 at `/usr/local/cuda` | `nvcc --version` → `cuda_12.9` | `nvcc --version` |
| Nsight Compute `2025.2.1.x` at `/usr/local/cuda/bin/ncu` | bundled w/ CUDA 12.9 | `/usr/local/cuda/bin/ncu --version` |
| GPUs | 8 total (4 KGym + 4 train) | `nvidia-smi -L` |
| Docker daemon running | for `redis:7-alpine` | `docker ps` |
| Passwordless sudo for ncu | see Step 3 | `sudo -n /usr/local/cuda/bin/ncu --version` (no prompt) |

If you have fewer than 8 GPUs: edit `GPU_DEVICES` in the `.env` (Step 9) and
`trainer.n_gpus_per_node` in `run_8b_rl_from_8bsft_baseline_ncu.sh`.

## 2. Create the directory layout

```bash
mkdir -p \
  "$ROOT"/baseline/python_compat \
  "$ROOT"/envs \
  "$ROOT"/models/hkust-nlp \
  "$ROOT"/third_party/KernelGYM/drkernel/data/hkust-nlp \
  "$ROOT"/scripts \
  "$ROOT"/tmp \
  "$ROOT"/logs/drkernel_baseline_ncu_rl \
  "$ROOT"/checkpoints/drkernel_baseline_ncu
```

## 3. Passwordless ncu sudoers entry

`$USER` is `yubaifeng` on your box, so this is correct as-is:

```bash
echo "$USER ALL=(root) NOPASSWD: /usr/local/cuda/bin/ncu" | \
  sudo tee /etc/sudoers.d/ncu_profile && sudo chmod 0440 /etc/sudoers.d/ncu_profile
sudo -n /usr/local/cuda/bin/ncu --version    # must print version, no password prompt
```

## 4. Clone the code (ncu branch) + patch the hard-coded python path

```bash
git clone -b ncu https://github.com/brucexi999/KernelGYM.git \
  "$ROOT"/baseline/KernelGYM-upstream-sync-ncu
git -C "$ROOT"/baseline/KernelGYM-upstream-sync-ncu rev-parse --short HEAD   # expect ffd55e9
```

**4b. Patch `ncu_profile.py` (REQUIRED — not in the original runbook):**

```bash
sed -i \
  's#^DEFAULT_PYTHON = "/home/ubuntu/z84318463/envs/drkernel310/bin/python"#DEFAULT_PYTHON = "/home/yubaifeng/e84381970/envs/drkernel310/bin/python"#' \
  "$ROOT"/baseline/KernelGYM-upstream-sync-ncu/kernelgym/toolkit/kernelbench/ncu_profile.py
# verify:
grep -n '^DEFAULT_PYTHON' "$ROOT"/baseline/KernelGYM-upstream-sync-ncu/kernelgym/toolkit/kernelbench/ncu_profile.py
```

## 5. Pull the pre-adapted workspace scripts (ROOT_DIR already rewritten)

```bash
rsync -av "$SRC":"$SRCROOT"/transfer_yubaifeng/launch_drkernel_8b_rl_baseline_ncu.sh \
          "$SRC":"$SRCROOT"/transfer_yubaifeng/run_8b_rl_from_8bsft_baseline_ncu.sh \
          "$ROOT"/baseline/
rsync -av "$SRC":"$SRCROOT"/transfer_yubaifeng/sitecustomize.py "$ROOT"/baseline/python_compat/
chmod +x "$ROOT"/baseline/*_ncu.sh

# optional aux tooling (from the source workspace, not the kit)
rsync -av "$SRC":"$SRCROOT"/notes_ncu_sync.md "$SRC":"$SRCROOT"/CLAUDE.md "$ROOT"/
rsync -av "$SRC":"$SRCROOT"/scripts/monitor_ncu_per_turn_prompts.py "$ROOT"/scripts/ 2>/dev/null || true
rsync -av "$SRC":"$SRCROOT"/watch_critic_score_mean.py "$ROOT"/ 2>/dev/null || true

# confirm ROOT_DIR points at your box:
grep -n '^ROOT_DIR=' "$ROOT"/baseline/*_ncu.sh   # both → /home/yubaifeng/e84381970
```

## 6. Rebuild the Python env from pip freeze

```bash
rsync -av "$SRC":"$SRCROOT"/transfer_yubaifeng/drkernel310-requirements.txt "$ROOT"/
python3.10 -m venv "$ROOT"/envs/drkernel310
"$ROOT"/envs/drkernel310/bin/pip install --upgrade pip
"$ROOT"/envs/drkernel310/bin/pip install -r "$ROOT"/drkernel310-requirements.txt
```

Notes:
- Requires `python3.10` on your box (`sudo apt install python3.10 python3.10-venv`).
- The `verl @ git+…@c780fc34` line clones+builds VERL from GitHub; needs network
  + build tools. If it fails, install it separately afterward at that commit.
- vLLM and Ray pins must stay exactly as frozen — `sitecustomize.py`'s monkey-patch
  is written against that specific vLLM API surface (see its own comments).

## 7. Pull the SFT model (31 GB)

```bash
rsync -av --progress "$SRC":"$SRCROOT"/models/hkust-nlp/drkernel-8b-coldstart/ \
  "$ROOT"/models/hkust-nlp/drkernel-8b-coldstart/
```

(Final dir name must stay `drkernel-8b-coldstart` — the launcher hard-codes it.)

## 8. Pull the training data (~400 MB) + recreate symlinks

```bash
rsync -av --progress \
  "$SRC":"$SRCROOT"/third_party/KernelGYM/drkernel/data/hkust-nlp/cuda_llm_rl_thinking_1025.parquet \
  "$SRC":"$SRCROOT"/third_party/KernelGYM/drkernel/data/hkust-nlp/validation_data_thinking.parquet \
  "$ROOT"/third_party/KernelGYM/drkernel/data/hkust-nlp/

# symlinks must point at YOUR root, not the source root:
cd "$ROOT"/third_party/KernelGYM/drkernel/data/hkust-nlp && \
  ln -sf "$ROOT"/third_party/KernelGYM/drkernel/data/hkust-nlp/cuda_llm_rl_thinking_1025.parquet drkernel-rl-data.parquet && \
  ln -sf "$ROOT"/third_party/KernelGYM/drkernel/data/hkust-nlp/validation_data_thinking.parquet  drkernel-validation-data.parquet
```

## 9. KernelGYM `.env`

Pull the source server's `.env` (it's all relative paths + GPU layout — nothing
root-specific, so it transfers verbatim):

```bash
rsync -av "$SRC":"$SRCROOT"/baseline/KernelGYM-upstream-sync-ncu/.env \
  "$ROOT"/baseline/KernelGYM-upstream-sync-ncu/.env
```

Key fields (already correct for an 8-GPU box): `API_PORT=10907`,
`API_WORKERS=4`, `GPU_DEVICES=[0,1,2,3]`, `NODE_ID=baseline-gpu-0-1-2-3`,
`LOG_DIR=logs/kernelgym_gpu0123_ncu`. `KERNELGYM_ENABLE_NCU` is **not** in
`.env` (pydantic rejects unknown keys) — the launcher exports it. Adjust
`GPU_DEVICES` if you have fewer GPUs.

## 10. Pull the Redis image

```bash
docker pull redis:7-alpine
```

## 11. Launch

```bash
bash "$ROOT"/baseline/launch_drkernel_8b_rl_baseline_ncu.sh
```

Does: kill stale Ray/KGym → start KGym on GPU 0,1,2,3 with
`KERNELGYM_ENABLE_NCU=1` → wait for `/health` → start RL on GPU 4,5,6,7.
Pass-through args still work, e.g. `--save_freq 60 --val_before_train False`.

Logs:
- KGym boot: `"$ROOT"/baseline/KernelGYM-upstream-sync-ncu/logs/kernelgym_gpu0123_ncu/boot_*.log`
- Training: `"$ROOT"/logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log`

## 12. Smoke checks

```bash
curl http://127.0.0.1:10907/health
curl http://127.0.0.1:10907/workers/status
ps -ef | grep kernel.main_kernel | grep -v grep
ps -ef | grep '/usr/local/cuda/bin/ncu' | grep -v grep          # live NCU calls
grep "NCU-GATE"   "$ROOT"/logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log | head
grep "ncu_summary" "$ROOT"/logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log | head -1
python3 "$ROOT"/watch_critic_score_mean.py "$ROOT"/logs/drkernel_baseline_ncu_rl/drkernel_8b_rl_*.log
```

If steps print but **no `ncu_summary` ever appears**, the usual cause here is a
missed Step 4b (the `DEFAULT_PYTHON` patch) or the sudoers entry — verify both.

## Failure modes (same as original runbook)

| Symptom | Cause |
|---|---|
| `ExternalRayDistributedExecutor` AttributeError on first rollout | `sitecustomize.py` not pulled / `DRKERNEL_VLLM12_COMPAT=1` not exported (launcher exports it) |
| Every NCU call fails, `ncu_error` filled, no `ncu_summary` | sudoers missing/wrong user (`sudo -n … ncu --version` prompts) **or Step 4b skipped** |
| Hang before step 1, no error | stale Ray workers — re-run launcher |
| `No valid samples were selected after filtering` | `reward_model.reference_backend=pytorch` got dropped (run script sets it) |
| `/health` never responds | redis container failed — check `docker ps` for `kernelgym-redis` |
| OOM on start despite same GPU count | stale Ray plasma — `pkill ray::` then re-launch |
