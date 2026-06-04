# Opus Stage-0 Analysis & Report — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the completed 100-problem Opus Stage-0 sweep into a scientific analysis and two reports (self-contained HTML deep-dive + PPTX deck), serving both technical and exec audiences.

**Architecture:** Approach A — a shared analysis core (`load → analyze → figures`) emits one canonical `findings.json` + `figures/*.png`; two renderers consume it (`render_html.py` for HTML; the Anthropic `pptx` skill for the deck). Single source of truth → HTML and PPTX can't disagree.

**Tech Stack:** Python 3.10 (`drkernel310`), pandas, numpy, matplotlib (Agg), Jinja2, pytest; Anthropic `pptx` Agent Skill for the deck.

**Spec:** `docs/superpowers/specs/2026-06-02-opus-stage0-analysis-report-design.md`

**Conventions:**
- Interpreter: `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10` (call it `$PY`).
- Working package dir: `/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0/report/` (call it `REPORT/`).
- **This workspace is NOT a git repo.** "Commit" steps from the writing-plans template are replaced by a **Checkpoint** step (a no-op marker; optionally `cp -r` a snapshot). Do not run `git`.
- Run tests with: `cd REPORT && $PY -m pytest tests/ -v`.

---

### Task 0: Scaffold the report package

**Files:**
- Create dirs: `REPORT/`, `REPORT/templates/`, `REPORT/tests/`, `REPORT/figures/`

- [ ] **Step 1: Create directories**

Run:
```bash
mkdir -p /home/yubaifeng/e84381970/experiments/dynamic_distill_stage0/report/{templates,tests,figures}
```
Expected: dirs exist (`ls REPORT` shows `templates tests figures`).

- [ ] **Step 2: Checkpoint** — note Task 0 done (no git).

---

### Task 1: `load.py` — transcripts → tidy frames

**Files:**
- Create: `REPORT/load.py`
- Test: `REPORT/tests/test_load.py`

- [ ] **Step 1: Write the failing test** — `REPORT/tests/test_load.py`

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from load import categorize, load


def test_categorize_precedence():
    assert categorize("80_Gemm_Max_Subtract_GELU") == "Gemm"
    assert categorize("18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp") == "Matmul"
    assert categorize("1_Conv2D_ReLU_BiasAdd") == "Conv2d"            # case-insensitive
    assert categorize("13_ConvTranspose3d_Mean_Add_Softmax_Tanh_Scaling") == "ConvTranspose3d"
    assert categorize("28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply") == "BMM"


def test_load_shape_and_columns():
    dp, dr = load()
    assert len(dp) == 100
    for col in ["name", "category", "correct", "final_speedup", "decoy",
                "round0_correct", "feedback_fixed", "n_triton_jit", "uses_tl_dot"]:
        assert col in dp.columns
    assert int(dp["correct"].sum()) == 100
    assert int(dp["category"].value_counts().sum()) == 100
    assert len(dr) >= 100  # at least one round row per problem


def test_feedback_fixed_logic():
    dp, _ = load()
    sub = dp[(dp.correct) & (dp.best_round > 0)]
    assert bool(sub["feedback_fixed"].all())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd REPORT && $PY -m pytest tests/test_load.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'load'`.

- [ ] **Step 3: Write `REPORT/load.py`**

```python
"""Load the Opus Stage-0 all100 sweep into tidy pandas frames."""
import glob
import json
import os
import re

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_HERE, "..", "results", "all100")
TRANSCRIPTS = os.path.join(RESULTS_DIR, "transcripts")

# Order matters: most-specific patterns first (ConvTranspose3d before Conv3d).
CATEGORY_PATTERNS = ["ConvTranspose3d", "ConvTranspose2d", "Conv3d", "Conv2d",
                     "BMM", "Matmul", "Gemm"]


def categorize(name: str) -> str:
    for pat in CATEGORY_PATTERNS:
        if re.search(pat, name, re.I):
            return pat
    return "Other"


def _winning_round(t: dict) -> dict:
    """The rounds entry where the kernel became correct (best.round), else the last."""
    best = t.get("best") or {}
    br = best.get("round")
    rounds = t.get("rounds") or []
    if br is not None:
        for r in rounds:
            if r.get("round") == br:
                return r
    return rounds[-1] if rounds else {}


def _kernel_metrics(code: str) -> dict:
    code = code or ""
    return {
        "n_triton_jit": code.count("@triton.jit"),
        "uses_tl_dot": "tl.dot" in code,
        "uses_reduction": any(k in code for k in
                              ("tl.sum", "tl.max", "tl.min", "tl.argmax", "tl.argmin")),
        "kernel_loc": (code.count("\n") + 1) if code else 0,
    }


def load(transcripts_dir: str = TRANSCRIPTS):
    prob_rows, round_rows = [], []
    for f in sorted(glob.glob(os.path.join(transcripts_dir, "*.json"))):
        t = json.load(open(f))
        name = t["name"]
        best = t.get("best") or {}
        rounds = t.get("rounds") or []
        win = _winning_round(t)
        r0_eval = (rounds[0].get("eval") or {}) if rounds else {}
        km = _kernel_metrics(win.get("kernel_code"))
        prob_rows.append({
            "name": name,
            "problem_id": t.get("problem_id"),
            "category": categorize(name),
            "op_count": len(name.split("_")) - 1,
            "correct": bool(best.get("correct")),
            "final_speedup": best.get("speedup"),
            "decoy": bool((win.get("eval") or {}).get("decoy_kernel")),
            "n_rounds": t.get("n_rounds"),
            "best_round": best.get("round") if best.get("round") is not None else -1,
            "round0_correct": bool(r0_eval.get("correctness")),
            "feedback_fixed": bool(best.get("correct")) and (best.get("round") or 0) > 0,
            **km,
        })
        for r in rounds:
            ev = r.get("eval") or {}
            round_rows.append({
                "name": name,
                "category": categorize(name),
                "round": r.get("round"),
                "compiled": bool(ev.get("compiled")),
                "correctness": bool(ev.get("correctness")),
                "decoy_kernel": bool(ev.get("decoy_kernel")),
                "speedup": ev.get("speedup"),
            })
    return pd.DataFrame(prob_rows), pd.DataFrame(round_rows)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd REPORT && $PY -m pytest tests/test_load.py -v`
Expected: 3 passed.

- [ ] **Step 5: Checkpoint** — Task 1 done.

---

### Task 2: `analyze.py` — frames → `findings.json`

**Files:**
- Create: `REPORT/analyze.py`
- Test: `REPORT/tests/test_analyze.py`

- [ ] **Step 1: Write the failing test** — `REPORT/tests/test_analyze.py`

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from load import load
from analyze import analyze

_HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(_HERE, "..", "..", "baseline_8b", "extracted.json")


def _findings():
    dp, dr = load()
    return analyze(dp, dr, BASELINE, seed=0)


def test_headline_matches_frozen_run():
    f = _findings()["headline"]
    assert f["n"] == 100 and f["correct"] == 100
    assert f["fast@1"] == 99 and f["fast@1.5"] == 62
    assert f["decoy"] == 0
    assert abs(f["avg_rounds"] - 1.22) < 0.05


def test_speedup_stats():
    s = _findings()["speedup"]
    assert abs(s["median"] - 1.8131) < 1e-2
    assert abs(s["geomean"] - 2.6629) < 1e-2
    assert s["median"] < s["geomean"] < s["arith_mean"]      # heavy-tail ordering
    assert abs(s["max"] - 1331.49) < 1.0


def test_category_counts():
    bc = _findings()["by_category"]
    assert sum(c["n"] for c in bc.values()) == 100
    assert bc["Gemm"]["n"] == 19 and bc["Conv2d"]["n"] == 21


def test_baseline_peak_and_bootstrap_deterministic():
    b = _findings()["baseline"]
    assert "NCU" in b and 0.50 <= b["NCU"]["correctness"] <= 0.70
    # bootstrap is seeded -> two runs identical
    assert _findings()["speedup"]["median_ci95"] == _findings()["speedup"]["median_ci95"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd REPORT && $PY -m pytest tests/test_analyze.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'analyze'`.

- [ ] **Step 3: Write `REPORT/analyze.py`**

```python
"""Compute the canonical findings.json from the tidy frames."""
import json
import math
import statistics

import numpy as np


def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def _bootstrap_ci(xs, stat, n=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    arr = np.array([x for x in xs if x is not None], dtype=float)
    boots = [stat(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 4), round(float(hi), 4)]


def load_baseline(path: str) -> dict:
    """extracted.json = {run: {step: {correctness_rate, fast@1_in_all, fast@1.5_in_all,...}}}.
    Return the per-step PEAK for each run (the strongest 8B comparison point)."""
    data = json.load(open(path))
    out = {}
    for run, steps in data.items():
        rows = list(steps.values())
        out[run] = {
            "correctness": round(max(r.get("correctness_rate", 0) for r in rows), 3),
            "fast@1": round(max(r.get("fast@1_in_all", 0) for r in rows), 3),
            "fast@1.5": round(max(r.get("fast@1.5_in_all", 0) for r in rows), 3),
        }
    return out


def analyze(df_problems, df_rounds, baseline_path, seed=0):
    dp = df_problems
    n = len(dp)
    correct = dp[dp.correct]
    spds = [s for s in correct.final_speedup.tolist() if s and s > 0]

    findings = {
        "headline": {
            "n": n,
            "correct": int(dp.correct.sum()),
            "fast@1": sum(1 for s in spds if s >= 1.0),
            "fast@1.5": sum(1 for s in spds if s >= 1.5),
            "decoy": int(dp.decoy.sum()),
            "avg_rounds": round(float(dp.n_rounds.mean()), 3),
        },
        "speedup": {
            "median": round(statistics.median(spds), 4),
            "geomean": round(_geomean(spds), 4),
            "arith_mean": round(statistics.fmean(spds), 4),
            "max": round(max(spds), 2),
            "median_ci95": _bootstrap_ci(spds, np.median, seed=seed),
            "geomean_ci95": _bootstrap_ci(
                spds, lambda a: math.exp(np.mean(np.log(a))), seed=seed),
        },
        "by_category": {},
        "rounds": {
            "round0_correct": int(dp.round0_correct.sum()),
            "feedback_fixed": int(dp.feedback_fixed.sum()),
        },
        "fusion": {
            "uses_tl_dot": int(dp.uses_tl_dot.sum()),
            "uses_reduction": int(dp.uses_reduction.sum()),
            "mean_triton_jit": round(float(dp.n_triton_jit.mean()), 2),
        },
        "case_studies": {},
        "baseline": load_baseline(baseline_path),
    }

    for cat, g in dp.groupby("category"):
        cspd = [s for s in g[g.correct].final_speedup.tolist() if s and s > 0]
        findings["by_category"][cat] = {
            "n": int(len(g)),
            "correct_rate": round(float(g.correct.mean()), 3),
            "geomean_speedup": round(_geomean(cspd), 3) if cspd else None,
            "fast@1.5_rate": round(sum(s >= 1.5 for s in cspd) / len(g), 3),
        }

    top = correct.sort_values("final_speedup", ascending=False).head(5)
    findings["case_studies"]["top"] = [
        {"name": r["name"], "speedup": round(r.final_speedup, 2), "category": r.category}
        for _, r in top.iterrows()
    ]
    convs = correct[correct.category.str.contains("Conv")].sort_values("final_speedup")
    if len(convs):
        r = convs.iloc[0]
        findings["case_studies"]["modest_conv"] = {
            "name": r["name"], "speedup": round(r.final_speedup, 2), "category": r.category}

    # sanity asserts — match the frozen run
    assert findings["headline"]["correct"] == 100, findings["headline"]
    assert findings["headline"]["decoy"] == 0, findings["headline"]
    assert sum(c["n"] for c in findings["by_category"].values()) == 100
    return findings


def write_findings(findings, out_path):
    json.dump(findings, open(out_path, "w"), indent=2)
    return out_path
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd REPORT && $PY -m pytest tests/test_analyze.py -v`
Expected: 4 passed.

- [ ] **Step 5: Checkpoint** — Task 2 done.

---

### Task 3: `figures.py` — `findings` + frames → 6 PNGs

**Files:**
- Create: `REPORT/figures.py`
- Test: `REPORT/tests/test_figures.py`

- [ ] **Step 1: Write the failing test** — `REPORT/tests/test_figures.py`

```python
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from load import load
from analyze import analyze
from figures import make_all_figures

_HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(_HERE, "..", "..", "baseline_8b", "extracted.json")


def test_six_figures_produced():
    dp, dr = load()
    findings = analyze(dp, dr, BASELINE, seed=0)
    with tempfile.TemporaryDirectory() as d:
        paths = make_all_figures(findings, dp, d)
        assert set(paths) == {"f1", "f2", "f3", "f4", "f5", "f6"}
        for p in paths.values():
            assert os.path.getsize(p) > 1000              # non-trivial PNG
            assert open(p, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd REPORT && $PY -m pytest tests/test_figures.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'figures'`.

- [ ] **Step 3: Write `REPORT/figures.py`**

```python
"""Render the 6 report figures to PNG (matplotlib, Agg backend)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3})


def make_all_figures(findings, df_problems, outdir):
    os.makedirs(outdir, exist_ok=True)
    dp = df_problems
    correct = dp[dp.correct]
    spds = np.array([s for s in correct.final_speedup if s and s > 0], dtype=float)
    paths = {}

    # F1 — speedup histogram, log-x, with median + geomean lines
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.logspace(np.log10(spds.min()), np.log10(spds.max()), 30)
    ax.hist(spds, bins=bins, color="#4C78A8", edgecolor="white")
    ax.set_xscale("log")
    ax.axvline(findings["speedup"]["median"], color="#E45756", ls="--",
               label=f"median {findings['speedup']['median']:.2f}x")
    ax.axvline(findings["speedup"]["geomean"], color="#54A24B", ls="--",
               label=f"geomean {findings['speedup']['geomean']:.2f}x")
    ax.set_xlabel("speedup vs PyTorch (log)"); ax.set_ylabel("# problems"); ax.legend()
    ax.set_title("Opus kernel speedup distribution (n=100, all correct)")
    p = os.path.join(outdir, "f1_hist.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); paths["f1"] = p

    # F2 — speedup CDF
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.sort(spds); ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.step(xs, ys, where="post", color="#4C78A8")
    ax.set_xscale("log"); ax.axvline(1.5, color="#E45756", ls=":", label="1.5x")
    ax.set_xlabel("speedup (log)"); ax.set_ylabel("cumulative fraction"); ax.legend()
    ax.set_title("Speedup CDF")
    p = os.path.join(outdir, "f2_cdf.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); paths["f2"] = p

    # F3 — per-category speedup boxplot
    cats = sorted(correct.category.unique())
    data = [correct[correct.category == c].final_speedup.values for c in cats]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, tick_labels=cats, showfliers=True)
    ax.set_yscale("log"); ax.set_ylabel("speedup (log)")
    ax.set_title("Speedup by operator category")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    p = os.path.join(outdir, "f3_category.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); paths["f3"] = p

    # F4 — Opus vs 8B (correctness / fast@1 / fast@1.5)
    b = findings["baseline"]["NCU"]
    metrics = ["correctness", "fast@1", "fast@1.5"]
    opus = [findings["headline"]["correct"] / 100,
            findings["headline"]["fast@1"] / 100,
            findings["headline"]["fast@1.5"] / 100]
    eight = [b["correctness"], b["fast@1"], b["fast@1.5"]]
    x = np.arange(3); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w / 2, opus, w, label="Opus Stage 0", color="#54A24B")
    ax.bar(x + w / 2, eight, w, label="8B NCU-RL (peak)", color="#B279A2")
    ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate"); ax.legend()
    ax.set_title("Opus vs 8B RL baseline (level-2, n=100)")
    p = os.path.join(outdir, "f4_vs8b.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); paths["f4"] = p

    # F5 — round-0 vs feedback-fixed, by category (stacked)
    g = dp.groupby("category")
    r0 = g["round0_correct"].sum()
    ff = g["feedback_fixed"].sum()
    cats2 = list(r0.index)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(cats2, r0.values, label="correct at round 0", color="#4C78A8")
    ax.bar(cats2, ff.values, bottom=r0.values, label="fixed by feedback", color="#F58518")
    ax.set_ylabel("# problems"); ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title("Round-0 correct vs fixed-by-feedback, by category")
    p = os.path.join(outdir, "f5_rounds.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); paths["f5"] = p

    # F6 — Triton fusion primitives used
    fus = findings["fusion"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["tl.dot (matmul)", "reduction"],
           [fus["uses_tl_dot"], fus["uses_reduction"]],
           color=["#54A24B", "#4C78A8"])
    ax.set_ylabel("# kernels (of 100)")
    ax.set_title("Triton fusion primitives used")
    p = os.path.join(outdir, "f6_fusion.png"); fig.tight_layout(); fig.savefig(p); plt.close(fig); paths["f6"] = p

    return paths
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd REPORT && $PY -m pytest tests/test_figures.py -v`
Expected: 1 passed.

- [ ] **Step 5: Checkpoint** — Task 3 done.

---

### Task 4: `render_html.py` + template → self-contained `report.html`

**Files:**
- Create: `REPORT/render_html.py`
- Create: `REPORT/templates/report.html.j2`
- Test: `REPORT/tests/test_render_html.py`

- [ ] **Step 1: Write the failing test** — `REPORT/tests/test_render_html.py`

```python
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from load import load
from analyze import analyze
from figures import make_all_figures
from render_html import render

_HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(_HERE, "..", "..", "baseline_8b", "extracted.json")
TEMPLATE = os.path.join(_HERE, "..", "templates", "report.html.j2")


def test_html_is_self_contained_and_has_numbers():
    dp, dr = load()
    findings = analyze(dp, dr, BASELINE, seed=0)
    with tempfile.TemporaryDirectory() as d:
        figs = make_all_figures(findings, dp, d)
        out = os.path.join(d, "report.html")
        render(findings, figs, TEMPLATE, out)
        html = open(out).read()
        assert "100/100" in html or "100 / 100" in html      # headline correctness
        assert "1331" in html                                # max speedup
        assert html.count("data:image/png;base64,") == 6     # all 6 figs embedded
        assert "src=\"http" not in html and "src='http" not in html  # no external assets
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd REPORT && $PY -m pytest tests/test_render_html.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'render_html'`.

- [ ] **Step 3: Write `REPORT/render_html.py`**

```python
"""Render findings + figures into one self-contained HTML file."""
import base64

from jinja2 import Template


def _b64(path: str) -> str:
    data = base64.b64encode(open(path, "rb").read()).decode()
    return "data:image/png;base64," + data


def render(findings, figures, template_path, out_path):
    tmpl = Template(open(template_path).read())
    img = {k: _b64(v) for k, v in figures.items()}
    html = tmpl.render(f=findings, img=img)
    open(out_path, "w").write(html)
    return out_path
```

- [ ] **Step 4: Write `REPORT/templates/report.html.j2`**

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Opus Stage-0 — Dynamic Distillation Results</title>
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; max-width: 960px;
         margin: 0 auto; padding: 2rem; color: #1a1a1a; line-height: 1.5; }
  h1 { border-bottom: 3px solid #54A24B; padding-bottom: .3rem; }
  h2 { margin-top: 2.2rem; color: #333; border-left: 4px solid #4C78A8; padding-left: .6rem; }
  table { border-collapse: collapse; margin: 1rem 0; }
  th, td { border: 1px solid #ccc; padding: .4rem .8rem; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  .kpi { display: flex; gap: 1rem; flex-wrap: wrap; }
  .kpi div { background: #f4f8f4; border: 1px solid #cfe3cf; border-radius: 8px;
             padding: .8rem 1.2rem; }
  .kpi b { font-size: 1.6rem; color: #2c6e2c; display: block; }
  img { max-width: 100%; border: 1px solid #eee; border-radius: 6px; margin: .5rem 0; }
  .go { background: #eef7ee; border: 1px solid #54A24B; border-radius: 8px; padding: 1rem; }
  code { background: #f2f2f2; padding: .1rem .3rem; border-radius: 3px; }
  .muted { color: #666; font-size: .9rem; }
</style>
</head>
<body>

<h1>Opus Stage-0: can Opus solve the hard kernels the 8B can't?</h1>
<p class="muted">Dynamic-distillation Stage-0 gate · full level-2 KernelBench sweep · n={{ f.headline.n }} · same evaluator + val set as the 8B RL baseline.</p>

<h2>Executive summary</h2>
<div class="kpi">
  <div><b>{{ f.headline.correct }}/100</b> correct</div>
  <div><b>{{ f.headline['fast@1'] }}%</b> fast@1 (≥1.0×)</div>
  <div><b>{{ f.headline['fast@1.5'] }}%</b> fast@1.5 (≥1.5×)</div>
  <div><b>{{ f.headline.decoy }}</b> torch-fallback decoys</div>
  <div><b>{{ f.headline.avg_rounds }}</b> avg rounds</div>
</div>
<p>Opus + KernelGYM iterate-feedback solves <b>every</b> hard level-2 problem with real Triton kernels (zero decoys), at a median <b>{{ f.speedup.median }}×</b> / geomean <b>{{ f.speedup.geomean }}×</b> (max {{ f.speedup.max }}×). The 8B RL baseline peaks near {{ (f.baseline.NCU.correctness*100)|round|int }}% correct / {{ (f.baseline.NCU['fast@1']*100)|round|int }}% fast@1 / {{ (f.baseline.NCU['fast@1.5']*100)|round|int }}% fast@1.5 on the same set.</p>
<div class="go"><b>Recommendation: GO to Stage V2</b> (online hint injection). The distillation signal is real and concentrated in GEMM/Matmul fusions.</div>

<h2>Opus vs 8B RL baseline</h2>
<img src="{{ img.f4 }}" alt="Opus vs 8B">
<table>
<tr><th>metric</th><th>Opus Stage 0</th><th>8B NCU-RL (peak)</th></tr>
<tr><td>correctness</td><td>{{ f.headline.correct }}%</td><td>{{ (f.baseline.NCU.correctness*100)|round(1) }}%</td></tr>
<tr><td>fast@1</td><td>{{ f.headline['fast@1'] }}%</td><td>{{ (f.baseline.NCU['fast@1']*100)|round(1) }}%</td></tr>
<tr><td>fast@1.5</td><td>{{ f.headline['fast@1.5'] }}%</td><td>{{ (f.baseline.NCU['fast@1.5']*100)|round(1) }}%</td></tr>
</table>

<h2>Speedup distribution (heavy-tailed)</h2>
<p>Median <b>{{ f.speedup.median }}×</b> (95% CI {{ f.speedup.median_ci95 }}), geomean <b>{{ f.speedup.geomean }}×</b> (95% CI {{ f.speedup.geomean_ci95 }}), arithmetic mean {{ f.speedup.arith_mean }}× — the arithmetic mean is dominated by a single {{ f.speedup.max }}× outlier, so we report median/geomean.</p>
<img src="{{ img.f1 }}" alt="histogram">
<img src="{{ img.f2 }}" alt="cdf">

<h2>Where the signal lives — by operator category</h2>
<img src="{{ img.f3 }}" alt="by category">
<table>
<tr><th>category</th><th>n</th><th>correct</th><th>geomean speedup</th><th>fast@1.5</th></tr>
{% for cat, c in f.by_category.items() %}
<tr><td>{{ cat }}</td><td>{{ c.n }}</td><td>{{ (c.correct_rate*100)|round|int }}%</td><td>{{ c.geomean_speedup }}×</td><td>{{ (c['fast@1.5_rate']*100)|round|int }}%</td></tr>
{% endfor %}
</table>

<h2>Iterate-with-feedback is load-bearing</h2>
<p>{{ f.rounds.round0_correct }} problems were correct at round 0; {{ f.rounds.feedback_fixed }} were compile-but-wrong on round 0 and fixed by KernelGYM error feedback.</p>
<img src="{{ img.f5 }}" alt="rounds">

<h2>Are the speedups real?</h2>
<p>Decoy (torch-fallback) kernels: <b>{{ f.headline.decoy }}/100</b>. {{ f.fusion.uses_tl_dot }} kernels use <code>tl.dot</code> (real matmul), {{ f.fusion.uses_reduction }} use Triton reductions.</p>
<img src="{{ img.f6 }}" alt="fusion">

<h2>Case studies</h2>
<table>
<tr><th>problem</th><th>category</th><th>speedup</th></tr>
{% for c in f.case_studies.top %}
<tr><td>{{ c.name }}</td><td>{{ c.category }}</td><td>{{ c.speedup }}×</td></tr>
{% endfor %}
{% if f.case_studies.modest_conv %}
<tr><td>{{ f.case_studies.modest_conv.name }} <span class="muted">(modest, for contrast)</span></td><td>{{ f.case_studies.modest_conv.category }}</td><td>{{ f.case_studies.modest_conv.speedup }}×</td></tr>
{% endif %}
</table>

<h2>Threats to validity</h2>
<ul>
<li>These are <b>raw validation problems</b>, not mined 8B fail-traces — the proposal's stratified mini-probe still needs real 8B failures (requires RL training to run in this workspace).</li>
<li>n=100, single run; speedups carry measurement variance.</li>
<li><b>Data integrity:</b> 19 problems initially errored on a stream-buffer bug in the Opus proxy (<code>claude-code-server.py</code>); the bug was fixed (subprocess <code>limit=64 MiB</code>) and all victims re-run cleanly — zero readline errors in the final run.</li>
</ul>

<p class="muted">Reproducibility: <code>$PY run_report.py</code> · data: <code>results/all100/</code> · bootstrap seed=0.</p>
</body>
</html>
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd REPORT && $PY -m pytest tests/test_render_html.py -v`
Expected: 1 passed.

- [ ] **Step 6: Checkpoint** — Task 4 done.

---

### Task 5: `run_report.py` driver — end-to-end HTML + slide outline

**Files:**
- Create: `REPORT/run_report.py`
- Test: `REPORT/tests/test_run_report.py`

- [ ] **Step 1: Write the failing test** — `REPORT/tests/test_run_report.py`

```python
import os, sys, subprocess
_HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(_HERE)
PY = "/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10"


def test_driver_produces_all_artifacts():
    subprocess.run([PY, "run_report.py"], cwd=REPORT, check=True)
    for fn in ["findings.json", "report.html", "slide_outline.md"]:
        assert os.path.getsize(os.path.join(REPORT, fn)) > 0
    figs = os.listdir(os.path.join(REPORT, "figures"))
    assert sum(1 for x in figs if x.endswith(".png")) >= 6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd REPORT && $PY -m pytest tests/test_run_report.py -v`
Expected: FAIL (`run_report.py` missing → CalledProcessError / file not found).

- [ ] **Step 3: Write `REPORT/run_report.py`**

```python
"""Driver: load -> analyze -> figures -> HTML, and emit the pptx slide outline."""
import os

from load import load
from analyze import analyze, write_findings
from figures import make_all_figures
from render_html import render

_HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(_HERE, "..", "baseline_8b", "extracted.json")
TEMPLATE = os.path.join(_HERE, "templates", "report.html.j2")


def write_slide_outline(f, out_path):
    b = f["baseline"]["NCU"]
    top = f["case_studies"]["top"]
    lines = [
        "# Opus Stage-0 — slide outline (for the pptx skill)",
        "",
        "## Slide 1 — Title",
        "Opus Stage-0: dynamic distillation go/no-go · full level-2 sweep (n=100)",
        "",
        "## Slide 2 — Executive summary (use figures/f4_vs8b.png)",
        f"- {f['headline']['correct']}/100 correct · fast@1 {f['headline']['fast@1']}% · "
        f"fast@1.5 {f['headline']['fast@1.5']}% · {f['headline']['decoy']} decoys · "
        f"avg {f['headline']['avg_rounds']} rounds",
        f"- 8B NCU-RL peak: {b['correctness']*100:.0f}% / {b['fast@1']*100:.0f}% / {b['fast@1.5']*100:.0f}%",
        "- Recommendation: GO to Stage V2",
        "",
        "## Slide 3 — Speedup distribution (figures/f1_hist.png, figures/f2_cdf.png)",
        f"- median {f['speedup']['median']}x · geomean {f['speedup']['geomean']}x · max {f['speedup']['max']}x",
        "",
        "## Slide 4 — Where the signal lives (figures/f3_category.png)",
        "- GEMM/Matmul fusions carry the distillation signal; Conv modest",
        "",
        "## Slide 5 — Iterate-with-feedback (figures/f5_rounds.png)",
        f"- round-0 correct {f['rounds']['round0_correct']} · fixed-by-feedback {f['rounds']['feedback_fixed']}",
        "",
        "## Slide 6 — Speedups are real (figures/f6_fusion.png)",
        f"- 0 decoys · {f['fusion']['uses_tl_dot']} use tl.dot · {f['fusion']['uses_reduction']} use reductions",
        "",
        "## Slide 7 — Case studies",
    ] + [f"- {c['name']} ({c['category']}): {c['speedup']}x" for c in top] + [
        "",
        "## Slide 8 — Threats to validity & next steps",
        "- raw val problems (not mined 8B fail-traces); n=100 single run",
        "- data integrity: stream-buffer bug fixed, 19 victims re-run clean",
        "- V2 needs real 8B fail-traces once RL training runs here",
    ]
    open(out_path, "w").write("\n".join(lines))
    return out_path


def main():
    dp, dr = load()
    findings = analyze(dp, dr, BASELINE, seed=0)
    write_findings(findings, os.path.join(_HERE, "findings.json"))
    figs = make_all_figures(findings, dp, os.path.join(_HERE, "figures"))
    render(findings, figs, TEMPLATE, os.path.join(_HERE, "report.html"))
    write_slide_outline(findings, os.path.join(_HERE, "slide_outline.md"))
    print("wrote findings.json, figures/, report.html, slide_outline.md")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd REPORT && $PY -m pytest tests/test_run_report.py -v`
Expected: 1 passed. Then run the full suite: `cd REPORT && $PY -m pytest tests/ -v` → all pass.

- [ ] **Step 5: Eyeball the HTML**

Open `REPORT/report.html` in a browser (or `$PY -m http.server` from `REPORT/`). Confirm KPIs, all 6 charts render, tables populated.

- [ ] **Step 6: Checkpoint** — Task 5 done. HTML deliverable complete.

---

### Task 6: PPTX deck via the Anthropic `pptx` skill

**Files:**
- Produces: `REPORT/report.pptx`
- Inputs: `REPORT/slide_outline.md`, `REPORT/figures/*.png`

> This task is **skill-driven**, not unit-tested. The `pptx` skill builds and visually self-checks the deck.

- [ ] **Step 1: Install the Anthropic skills marketplace** (requires user confirmation)

Run in the Claude Code session: `/plugin marketplace add anthropics/skills`
Then install the document skill: `/plugin install pptx@anthropics-skills` (exact id per the marketplace listing).
Expected: `pptx` skill shows in the available skills list.

- [ ] **Step 2: Invoke the `pptx` skill to build the deck**

Prompt the skill: *"Build `REPORT/report.pptx` from `REPORT/slide_outline.md`. One slide per `##` heading; embed the referenced `figures/*.png` full-width; keep bullets as written. Title slide first, GO recommendation prominent on slide 2."*
Expected: `REPORT/report.pptx` created.

- [ ] **Step 3: Verify the deck opens and has the right slide count**

Run:
```bash
$PY -c "from pptx import Presentation; p=Presentation('/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0/report/report.pptx'); print('slides:', len(p.slides.__iter__.__self__._sldIdLst))" 2>/dev/null || \
$PY -c "from pptx import Presentation; p=Presentation('report.pptx'); print('slides:', len(p.slides._sldIdLst))"
```
Expected: prints slides: 8 (±, matching the outline). If `python-pptx` import fails, the skill's own environment handled rendering — instead confirm the file exists and is >10 KB.

- [ ] **Step 4: Cross-check numbers**

Open the deck; confirm slide 2 headline numbers match `findings.json` (100/100, 99, 62, 0 decoys). Both renderers read the same `findings.json`, so they should agree by construction.

- [ ] **Step 5: Checkpoint** — Task 6 done. Both deliverables complete.

---

## Self-Review

**1. Spec coverage:**
- Data sources (spec §2) → Task 1 `load.py` (transcripts, problems via name) + Task 2 baseline loader. ✓
- 5 units + driver (spec §3) → Tasks 1–5; PPTX skill (spec §3.5) → Task 6. ✓
- Deep-dive analyses (spec §4): distribution+CIs (Task 2/3 F1,F2), per-category (F3/table), rounds (F5), decoy+fusion (F6), case studies (Task 2/HTML), 8B head-to-head (F4/table). ✓
- Both audiences (spec §5): exec summary + technical sections + case studies + threats + reproducibility in template (Task 4) and slide outline (Task 5). ✓
- Outputs (spec §6) → Task 5 driver + Task 6. ✓
- Prereqs/pptx install (spec §6) → Task 6 Step 1. ✓
- Verification (spec §7) → test_analyze asserts + Task 5 eyeball + Task 6 cross-check. ✓
- Out-of-scope (spec §8): no live re-eval (uses recorded `eval`), no web, no D3, no deep NLP. ✓

**2. Placeholder scan:** No "TBD"/"add error handling"/"similar to". Every code step has complete code; the only non-coded step is the `pptx` skill invocation (inherently skill-driven, with a concrete prompt + verification). ✓

**3. Type consistency:** `load()` returns `(df_problems, df_rounds)`; `analyze(df_problems, df_rounds, baseline_path, seed)` → `findings` dict; `make_all_figures(findings, df_problems, outdir)` → `{f1..f6}`; `render(findings, figures, template_path, out_path)`; `write_findings(findings, out_path)`; `write_slide_outline(f, out_path)`. Findings keys used in template/figures (`headline`, `speedup`, `by_category`, `rounds`, `fusion`, `case_studies`, `baseline.NCU`) all exist in `analyze()` output. ✓
