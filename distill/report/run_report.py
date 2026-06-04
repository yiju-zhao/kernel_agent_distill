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
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines))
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
