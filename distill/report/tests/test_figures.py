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
