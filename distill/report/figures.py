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
    lo, hi = spds.min(), spds.max()
    bins = np.logspace(np.log10(lo), np.log10(hi if hi > lo else lo * 1.01), 30)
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
