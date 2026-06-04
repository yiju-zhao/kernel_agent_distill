# Dynamic-Distillation Stage 0 — Opus Full Level-2 Sweep: Results Analysis & Report

**Date:** 2026-06-02
**Status:** Design (approved approach A)
**Owner:** eason

## 1. Goal & central thesis

Analyze the completed 100-problem Opus sweep (`experiments/dynamic_distill_stage0/results/all100/`) scientifically and produce **two reports** — an HTML deep-dive and a PPTX deck — serving **both** technical and exec audiences.

**Central claim the report defends:** On the 100 hard level-2 KernelBench problems, Opus + KernelGYM iterate-feedback achieves **100/100 correct, 99% fast@1, 62% fast@1.5, 0 torch-fallback decoys, avg 1.22 rounds**, vastly exceeding the 8B RL baseline (~0.60 / 0.47 / 0.10). The distillation signal **concentrates in GEMM/Matmul fusions** (heavy-tailed speedups up to 1331x); Conv/ConvTranspose gains are modest (~1.2–1.5x). Iterate-with-feedback is load-bearing (compile-but-wrong round-0 → fixed). → **Supports GO-to-V2** (online hint injection).

## 2. Data sources (inputs, read-only)

| Source | What it gives |
|---|---|
| `results/all100/results.jsonl` | per-problem `best{correct,speedup,round}`, `n_rounds`, `name`, `problem_id` |
| `results/all100/transcripts/*.json` (100) | per-round `opus_text`, `kernel_code`, `eval{status,compiled,correctness,decoy_kernel,speedup}` |
| `problems_all100.jsonl` | problem definitions (entry_point, reference source) — for category/labels |
| `baseline_8b/extracted.json`, `baseline_8b/COMPARISON.md` | 8B NCU-RL baseline aggregates for head-to-head |

**Data-integrity note (carry into report):** 2 problems (77, 84) were originally empty "bug-stub" transcripts from a readline-buffer bug in `utils/claude-code-server.py`; the bug was fixed (subprocess `limit=64 MiB`) and those + 17 other victims (8, 9, 85–99) were re-run cleanly. Originals preserved in `results/all100/_bugstub_transcripts/`.

## 3. Architecture — Approach A: shared analysis core + two renderers

All code lives in `experiments/dynamic_distill_stage0/report/`. Run with the `drkernel310` interpreter. Five bounded units + one driver:

### 3.1 `load.py` — data → tidy frames
- `load() -> (df_problems, df_rounds)`.
- `df_problems`: one row per problem. Derived columns:
  - `category` ∈ {Gemm, Matmul, BMM, Conv2d, Conv3d, ConvTranspose2d, ConvTranspose3d} via regex on `name`.
  - `op_count` = number of fused ops (token count in name).
  - `correct`, `final_speedup`, `decoy`, `n_rounds`, `round0_correct`, `feedback_fixed` (correct ∧ best.round>0).
  - kernel-code metrics parsed from the winning round's `kernel_code`: `n_triton_jit` (count of `@triton.jit`), `uses_tl_dot` (matmul), `uses_reduction`, `kernel_loc`.
- `df_rounds`: long form, one row per (problem, round) with eval fields — for the rounds analysis.
- Depends on: `json`, `re`, `pandas`.

### 3.2 `analyze.py` — frames → `findings.json` (pure)
- Headline KPIs (correct, fast@1, fast@1.5, decoy count, avg rounds).
- Speedup stats: **median + geometric mean** (heavy tail → arithmetic mean reported but de-emphasized), with **bootstrap 95% CIs** (numpy resample, fixed seed passed in — no `Math.random`/wall-clock).
- Per-category aggregates: n, correctness, geomean speedup, fast@1.5 rate.
- Rounds analysis: round-0-correct vs feedback-fixed counts; speedup by round bucket.
- Decoy audit: count + assert 0.
- Fusion-pattern tallies: how many kernels use `tl.dot`, reductions, fused epilogues; correlate with speedup band.
- Case-study selection: top-5 by speedup + 1 representative modest Conv.
- 8B head-to-head: load `extracted.json`, build comparison table.
- `analyze(df_problems, df_rounds, baseline) -> findings: dict`; writes `findings.json`.
- **Sanity asserts:** category counts sum to 100; correct == 100; decoy == 0; numbers match the known live tally (100/100, fast@1=99, fast@1.5=62, median≈1.81x).

### 3.3 `figures.py` — `findings` + frames → `figures/*.png`
Matplotlib (Agg), one shared `rcParams` style. Figures:
- **F1** speedup histogram, log-x, with median + geomean vlines.
- **F2** speedup CDF (log-x).
- **F3** per-category speedup boxplot/strip.
- **F4** Opus-vs-8B grouped bars (correctness / fast@1 / fast@1.5).
- **F5** round-0 vs feedback-fixed stacked bars (overall + by category).
- **F6** fusion-type composition vs speedup band.
- `make_all_figures(findings, df, outdir)`.

### 3.4 `render_html.py` — self-contained `report.html`
- Jinja2 template `templates/report.html.j2`; PNGs embedded base64 (single file, no external assets).
- `render(findings, figures_dir, out)`.

### 3.5 PPTX — via Anthropic `pptx` skill (not a hand-written module)
- Driver writes `slide_outline.md` (distilled exec narrative + which figures per slide) from `findings.json`.
- The **Anthropic `pptx` skill** (installed via `/plugin marketplace add anthropics/skills`) is invoked during execution to build `report.pptx` from that outline + the same `figures/*.png`. HTML and PPTX numbers therefore share one source (`findings.json`).

### 3.6 `run_report.py` — driver
Wires `load → analyze → figures → render_html`, then emits `slide_outline.md`. PPTX is the final skill-driven step.

## 4. Report narrative (both audiences, one content tree)

1. **Exec summary** (HTML top / first ~3 slides): thesis, headline KPI table, one hero chart (F4), the GO-to-V2 recommendation.
2. **Speedup distribution & magnitude** (F1, F2) — heavy-tailed; median/geomean with CIs; why those statistics.
3. **Where the signal lives** (F3) — per-category; GEMM/Matmul carry it, Conv modest.
4. **Iterate-with-feedback** (F5) — round-0 vs feedback-fixed; uplift; load-bearing mechanism.
5. **Are the speedups real?** — decoy audit (0/100) + fusion-pattern mining (F6).
6. **Case studies** — 1331x `Gemm_Max_Subtract_GELU`, 115x `Matmul_…LogSumExp`, 47x `Gemm_Divide_Sum_Scaling`, + one ~1.2x Conv for contrast; show the fused kernel snippet + why it's fast.
7. **Threats to validity** — raw val problems (not mined 8B fail-traces); n=100 single run; speedup measurement variance; data-integrity note (readline bug fixed, victims re-run).
8. **Implication** — GO-to-V2; what V2 needs next (real 8B fail-traces once RL training runs here).
9. **Reproducibility footer** — exact commands, data paths, bootstrap seed.

## 5. Outputs

```
experiments/dynamic_distill_stage0/report/
  load.py  analyze.py  figures.py  render_html.py  run_report.py
  templates/report.html.j2
  findings.json
  figures/*.png
  slide_outline.md
  report.html
  report.pptx
```

## 6. Prerequisites
- HTML path: **zero installs** (`pandas`, `numpy`, `matplotlib`, `scipy`, `Jinja2` already in `drkernel310`).
- PPTX path: install Anthropic skills marketplace — `/plugin marketplace add anthropics/skills` (then `/plugin install pptx` or equivalent). **Requires user action / confirmation** before execution.

## 7. Verification
- `analyze.py` sanity asserts (Section 3.2) must pass.
- Cross-check headline numbers against the already-computed live tally.
- Open `report.html` in a browser; rely on the pptx skill's own visual self-check for the deck.
- Single-source guarantee: both renderers read `findings.json`, so HTML and PPTX cannot disagree.

## 8. Out of scope (YAGNI)
- No live re-evaluation of kernels — use recorded `eval` from transcripts.
- No web research / external data fetching.
- No interactive D3 charts (matplotlib static PNGs; d3-viz deferred).
- No deep NLP of `opus_text` beyond length + fusion keyword scan.
- This workspace is **not a git repo**, so the design doc is written but **not committed**.
