# distill/ — Dynamic-distillation Stage-0

Opus-as-teacher experiments: a GEAK-style loop (generate → evaluate → rich-reflect →
optimize, + RAG templates) that turns Opus into a **pure-Triton kernel teacher with no
training**, measured against a strict AST gate on the new-standard sandbox (:10908).

**Headline result:** `results/geak_conv_probe_xhigh/` — **4/4 conv strict-pass**
(correct + pure-Triton), 3 of 4 faster than cuDNN, at xhigh effort with the conv template.
Verified non-hacked: `results/geak_conv_probe_xhigh/hack_probe/REPORT.md`.
**Baseline for contrast:** `results/all100_newstd/` — 16/100 strict under the same gate
without the GEAK scaffolding. Read `progress/2026-06-03.md` and `progress/2026-06-04.md`
before changing anything here.

## Layout

```
distill/
  opus_client.py     Opus wrapper (stream salvage, extraction). Sibling-imported by geak/ + legacy/ — keep at top.
  serve_opus.py      Launcher for the OpenAI-compatible Opus proxy (:8001). Documented service; do not move.
  geak/              The active harness:
      run_set.py       driver — iterate a problem set, resumable, routes eval backend (local :10908 / npu_remote)
      geak_loop.py     per-problem correctness→optimize loop
      eval_client.py   :10908 new-standard sandbox client   · remote_eval_client.py  NPU relay client
      reflector.py     AST-violation feedback   · rag.py  template retrieval   · show.py  run status snapshot
      make_fastset.py / make_npu_problems.py   problem-set generators
      templates/  Triton reference kernels (conv, matmul, reduction, softmax, elementwise)
      tests/      unit tests (run: `$PY -m pytest geak/tests -q`)
      run_npu_conv10_xhigh.sh   NPU-remote pilot launcher
  problems/          all problems_*.jsonl + the npu_conv10 note .md files
  results/           the evidence — one dir per run (results.jsonl + transcripts/); _recovered/ holds salvaged kernels
  logs/              historical run logs (gitignored; reproducible output)
  legacy/            superseded one-off scripts (old :10907 probes, AST regrade, dataset selector, repros)
  tools/             monitoring utilities (stream_probe_log.py, watch_new_transcripts.py)
  progress/          dated progress logs (append-only history)
  report/            slide/PDF deck generation        baseline_8b/   8B RL comparison data
```

## Entry points

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
cd /home/yubaifeng/e84381970/drkernel-lab/distill

$PY geak/show.py                     # run status snapshot (reads logs/run_set.log)

# launch a run (detached, resumable); default --problems is problems/problems_L2_100.jsonl
OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus setsid nohup $PY geak/run_set.py \
  --problems problems/problems_conv_probe.jsonl --limit 4 --out-dir results/<name> \
  >> logs/<name>.log 2>&1 & disown
```

## Where things moved (2026-06-10 restructure)

The top level used to hold ~25 loose files. They were grouped without changing the
documented entry points (`serve_opus.py`, `opus_client.py`, `geak/run_set.py` stay put):

| Old top-level location | Now |
|---|---|
| `problems_*.jsonl` | `problems/` |
| `*.log`, `geak/*.log`, the stale `*.pid` | `logs/` (pid deleted) |
| `probe.py`, `probe_newstd.py`, `kernelgym_eval.py`, `regrade_ast.py`, `select_problems.py`, `repro_readline_limit.py`, `fused_softmax.py`, `test_regrade_ast.py` | `legacy/` |
| `stream_probe_log.py`, `watch_new_transcripts.py` | `tools/` |
| `geak/npu_conv10_*.md` | `problems/` |
| `results/recovered_*.py` | `results/_recovered/` |

The deleted `problems_all100.jsonl` is now `problems/problems_L2_100.jsonl` (the full
100-problem set); defaults that pointed at the old name were updated to it.
