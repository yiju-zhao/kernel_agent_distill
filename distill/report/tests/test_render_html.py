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
