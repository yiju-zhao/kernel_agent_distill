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


def test_bootstrap_seed_is_used():
    dp, dr = load()
    a = analyze(dp, dr, BASELINE, seed=0)["speedup"]["median_ci95"]
    a2 = analyze(dp, dr, BASELINE, seed=0)["speedup"]["median_ci95"]
    b = analyze(dp, dr, BASELINE, seed=123)["speedup"]["median_ci95"]
    assert a == a2          # same seed -> identical
    assert a != b           # different seed -> different resample -> different CI
