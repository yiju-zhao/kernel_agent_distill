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
    with open(path) as fh:
        data = json.load(fh)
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
            # "_in_all" convention: numerator = correct kernels >=1.5x, denominator = ALL problems in the category (matches the headline fast@1.5 and the 8B baseline's fast@1.5_in_all). Do not switch to correct-only.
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

    # Frozen-run guards: only valid for the complete 100-problem, all-correct Stage-0 sweep.
    assert findings["headline"]["correct"] == 100, findings["headline"]
    assert findings["headline"]["decoy"] == 0, findings["headline"]
    assert sum(c["n"] for c in findings["by_category"].values()) == 100
    return findings


def write_findings(findings, out_path):
    with open(out_path, "w") as fh:
        json.dump(findings, fh, indent=2)
    return out_path
