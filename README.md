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
| `sandbox/`   | Three sibling KernelGYM eval-server variants (GPU :10908 / NPU / NPU-torchtriton) — see `sandbox/README.md`. `bash sandbox/gpu-kernelgym/start_gpu_newstd.sh` |
| `distill/`   | Experiment harness (`geak/`), `problems/` sets, **`results/` (the evidence)**, `progress/` logs, `logs/`, `legacy/` (superseded probes), `tools/` — see `distill/README.md` |
| `serving/`   | `claude-code-server.py` (OpenAI-compatible Opus proxy, :8001) + `qwen/` vLLM serving |
| `rl-baseline/` | 8B RL launchers, `python_compat/`, legacy-sandbox pin+patches+bootstrap |
| `setup/`     | INSTALL + per-arch requirements |
| `cluster/`   | `queue-relay/` — cross-site NPU verification relay (GB10 ↔ China verifier) |
| `data/`      | NPU problem sources (139 conv refs + zip carrier) consumed by `distill/geak/make_npu_problems.py` |
| `tools/`     | misc analysis tools |
| `docs/`      | proposal, specs, plans, notes |

## Quickstart on a fresh machine

Prereqs: NVIDIA GPU, CUDA-capable PyTorch + Triton (see `setup/`), `claude` CLI authenticated,
~10 GB disk. Read `setup/INSTALL.md`.

1. Python env: install from `setup/requirements-aarch64.txt` (GB10/aarch64) or
   `setup/drkernel310-requirements.txt` (x86 reference). Env must provide `redis-server`/`redis-cli`.
2. Redis: `redis-server --port 6379 --daemonize yes --dir <state-dir>`
3. Eval sandbox: `bash sandbox/gpu-kernelgym/start_gpu_newstd.sh` → `curl http://127.0.0.1:10908/health`
4. Opus proxy: `cd <scratch> && env -u CLAUDE_EFFORT OPUS_EFFORT=xhigh OPUS_HOST=127.0.0.1 OPUS_PORT=8001 \
     setsid nohup python3.10 <repo>/distill/serve_opus.py >> serve_opus.log 2>&1 & disown`
5. Smoke test (no GPU needed): `cd distill && python3.10 -m pytest geak/tests -q`
6. Run a probe: `OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus python3.10 distill/geak/run_set.py \
     --problems distill/problems/problems_conv_probe.jsonl --limit 4 --out-dir results/<name>`

Monitor: `python3.10 distill/geak/show.py` · Eval verdicts also persist in Redis
(`kernelgym_newstd:{task,result}:<task_id>` hashes — lost outputs are recoverable).

## Honest-numbers note

The old `distill/report/` outputs (`report.html`/`report.pdf`/`slides.*`) predated the
strict-standard correction (their "100/100" claims were retracted — see
`distill/progress/2026-06-03.md` §9–§11) and were **deleted 2026-06-11**; they are now
gitignored. Regenerate with `distill/report/run_report.py` before publishing — only the
tracked `projects/hack_probe_slides_*` decks are current. See `MIGRATION.md` for
pre-2026-06-04 path translation.
