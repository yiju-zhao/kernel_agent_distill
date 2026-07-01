"""Tests for the pass@k / Fast@X evaluation metric code.

Covers the pure/offline functions only (no model / no GPU):
  - metrics.pass_at_k.pass_at_k_unbiased
  - metrics.fast_at.compute_fast_at_indicators
  - run_eval_passk.trajectory_indicators / aggregate_pass_at_k / render_report_md

Run with pytest (`python -m pytest geak/tests/test_eval_passk.py`) from the
`distill/` dir, or as a plain script (`python geak/tests/test_eval_passk.py`)
when pytest is unavailable.
"""
import math
import os
import sys

# Make `import geak...` resolve when run directly from anywhere.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.metrics.pass_at_k import pass_at_k_unbiased
from geak.metrics.fast_at import compute_fast_at_indicators, fast_at_key
from geak.run_eval_passk import (
    trajectory_indicators,
    aggregate_pass_at_k,
    render_report_md,
)


# ---------------------------------------------------------------------------
# pass_at_k_unbiased — hand-verified values
# ---------------------------------------------------------------------------
def test_pass_at_k_basic_values():
    assert pass_at_k_unbiased(8, 1, 1) == 0.125          # c/n for k=1
    assert pass_at_k_unbiased(8, 0, 8) == 0.0            # no hits
    assert pass_at_k_unbiased(8, 1, 8) == 1.0            # k>=n, c>0 -> 1
    assert math.isclose(pass_at_k_unbiased(8, 4, 2), 1 - 6 / 28, rel_tol=0, abs_tol=1e-12)
    assert pass_at_k_unbiased(5, 5, 1) == 1.0            # all hit


def test_pass_at_k_k_clamped_when_k_gt_n():
    # k is clamped to n internally; k=10 with n=8,c=1 behaves like k=8 -> 1.0
    assert pass_at_k_unbiased(8, 1, 10) == 1.0
    # and matches the explicitly-clamped call
    assert pass_at_k_unbiased(8, 1, 10) == pass_at_k_unbiased(8, 1, 8)


def test_pass_at_k_degenerate_inputs_zero():
    assert pass_at_k_unbiased(0, 0, 1) == 0.0
    assert pass_at_k_unbiased(-3, 1, 1) == 0.0
    assert pass_at_k_unbiased(8, 1, 0) == 0.0
    assert pass_at_k_unbiased(8, 1, -2) == 0.0


def test_pass_at_k_k1_is_success_rate():
    # k=1 reduces to c/n for a spread of c values
    for c in range(0, 9):
        assert math.isclose(pass_at_k_unbiased(8, c, 1), c / 8, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# compute_fast_at_indicators
# ---------------------------------------------------------------------------
def test_fast_at_correct_and_fast():
    out = compute_fast_at_indicators(True, 1.5, thresholds=(1.0, 1.2))
    assert out == {"Fast@1.0": 1.0, "Fast@1.2": 1.0}


def test_fast_at_correct_but_slow():
    out = compute_fast_at_indicators(True, 0.9, thresholds=(1.0, 1.2))
    assert out == {"Fast@1.0": 0.0, "Fast@1.2": 0.0}


def test_fast_at_incorrect_is_zero_even_if_fast():
    out = compute_fast_at_indicators(False, 99.0, thresholds=(1.0, 1.2))
    assert out == {"Fast@1.0": 0.0, "Fast@1.2": 0.0}


def test_fast_at_speedup_none_treated_as_zero():
    out = compute_fast_at_indicators(True, None, thresholds=(1.0,))
    assert out == {"Fast@1.0": 0.0}


def test_fast_at_boundary_is_inclusive():
    # speedup == threshold should count (comparison is >=)
    out = compute_fast_at_indicators(True, 1.0, thresholds=(1.0, 1.2))
    assert out["Fast@1.0"] == 1.0
    assert out["Fast@1.2"] == 0.0


# ---------------------------------------------------------------------------
# trajectory_indicators — synthetic run_problem result dicts
# ---------------------------------------------------------------------------
def _empty_best_like():
    # Mirror geak_loop._empty_best().
    return {"correct": False, "ast_compliant": None, "speedup": None,
            "round": None, "rounds_to_correct": None, "rounds_to_best": None,
            "kernel_code": None}


def _round(correct):
    return {"phase": "fast", "round": 0, "eval": {"correct": correct}, "kernel_code": "x"}


def test_trajectory_unsolved():
    result = {"name": "p", "best": _empty_best_like(), "rounds": []}
    ind = trajectory_indicators(result, fast_thresholds=(1.0, 1.2))
    assert ind["correctness"] == 0.0
    assert ind["correctness_functional"] == 0.0
    assert ind["Fast@1.0"] == 0.0
    assert ind["Fast@1.2"] == 0.0


def test_trajectory_functional_correct_but_decoy():
    # A round was numerically correct (eval.correct=True) but never a strict
    # pass, so `best` stays empty. Functional=1, strict correctness=0.
    result = {"name": "p", "best": _empty_best_like(),
              "rounds": [_round(False), _round(True)]}
    ind = trajectory_indicators(result, fast_thresholds=(1.0, 1.2))
    assert ind["correctness"] == 0.0
    assert ind["correctness_functional"] == 1.0
    assert ind["Fast@1.0"] == 0.0
    assert ind["Fast@1.2"] == 0.0


def test_trajectory_strict_pass_speedup_1_3():
    result = {"name": "p",
              "best": {"correct": True, "ast_compliant": True, "speedup": 1.3},
              "rounds": [_round(True)]}
    ind = trajectory_indicators(result, fast_thresholds=(1.0, 1.2))
    assert ind["correctness"] == 1.0
    assert ind["correctness_functional"] == 1.0
    assert ind["Fast@1.0"] == 1.0
    assert ind["Fast@1.2"] == 1.0


def test_trajectory_strict_pass_speedup_1_1():
    result = {"name": "p",
              "best": {"correct": True, "ast_compliant": True, "speedup": 1.1},
              "rounds": [_round(True)]}
    ind = trajectory_indicators(result, fast_thresholds=(1.0, 1.2))
    assert ind["correctness"] == 1.0
    assert ind["Fast@1.0"] == 1.0
    assert ind["Fast@1.2"] == 0.0


def test_trajectory_handles_missing_best_and_rounds():
    # Defensive: absent keys should not crash.
    ind = trajectory_indicators({}, fast_thresholds=(1.0,))
    assert ind["correctness"] == 0.0
    assert ind["correctness_functional"] == 0.0
    assert ind["Fast@1.0"] == 0.0


def test_trajectory_strict_pass_speedup_none_gives_fast_zero():
    # best.correct True but speedup None -> Fast@X all 0 (speedup treated as 0).
    result = {"name": "p",
              "best": {"correct": True, "ast_compliant": True, "speedup": None},
              "rounds": [_round(True)]}
    ind = trajectory_indicators(result, fast_thresholds=(1.0, 1.2))
    assert ind["correctness"] == 1.0
    assert ind["Fast@1.0"] == 0.0
    assert ind["Fast@1.2"] == 0.0


# ---------------------------------------------------------------------------
# aggregate_pass_at_k — 2 problems, 8 samples each
# ---------------------------------------------------------------------------
def _mk_samples(correct_hits, fast10_hits, n=8):
    """Build n indicator dicts; first `correct_hits` are strict-correct and the
    first `fast10_hits` also clear Fast@1.0."""
    samples = []
    for i in range(n):
        c = 1.0 if i < correct_hits else 0.0
        f = 1.0 if i < fast10_hits else 0.0
        samples.append({
            "correctness": c,
            "correctness_functional": c,
            "Fast@1.0": f,
            "Fast@1.2": 0.0,
        })
    return samples


def test_aggregate_pass_at_k_macro_average():
    indicator_keys = ["correctness", "correctness_functional", "Fast@1.0", "Fast@1.2"]
    k_list = [1, 8]
    per_problem = {
        # problem A: correctness c=2/8, Fast@1.0 c=1/8
        "A": _mk_samples(correct_hits=2, fast10_hits=1),
        # problem B: correctness c=6/8, Fast@1.0 c=3/8
        "B": _mk_samples(correct_hits=6, fast10_hits=3),
    }
    agg = aggregate_pass_at_k(per_problem, k_list, indicator_keys)

    assert agg["n_problems"] == 2

    # correctness pass@1 macro = (2/8 + 6/8)/2 = 0.5
    assert math.isclose(agg["per_indicator"]["correctness"][1], 0.5, abs_tol=1e-12)
    # correctness pass@8 macro = (1 + 1)/2 = 1.0 (both have c>0)
    assert math.isclose(agg["per_indicator"]["correctness"][8], 1.0, abs_tol=1e-12)

    # Fast@1.0 pass@1 macro = (1/8 + 3/8)/2 = 0.25
    assert math.isclose(agg["per_indicator"]["Fast@1.0"][1], 0.25, abs_tol=1e-12)
    # Fast@1.0 pass@8 macro = (1 + 1)/2 = 1.0
    assert math.isclose(agg["per_indicator"]["Fast@1.0"][8], 1.0, abs_tol=1e-12)

    # Fast@1.2 has 0 hits everywhere -> pass@k = 0 for all k
    assert agg["per_indicator"]["Fast@1.2"][1] == 0.0
    assert agg["per_indicator"]["Fast@1.2"][8] == 0.0

    # per-problem hit counts recorded correctly
    assert agg["per_problem"]["A"]["hits"]["correctness"] == 2
    assert agg["per_problem"]["B"]["hits"]["Fast@1.0"] == 3
    assert agg["per_problem"]["A"]["n_samples"] == 8


def test_aggregate_empty_problem_set():
    agg = aggregate_pass_at_k({}, [1, 8], ["correctness"])
    assert agg["n_problems"] == 0
    # No problems -> vals empty -> mean falls back to 0.0
    assert agg["per_indicator"]["correctness"][1] == 0.0
    assert agg["per_indicator"]["correctness"][8] == 0.0


# ---------------------------------------------------------------------------
# render_report_md
# ---------------------------------------------------------------------------
def test_render_report_md_contains_rows_and_columns():
    indicator_keys = ["correctness", "correctness_functional", "Fast@1.0", "Fast@1.2"]
    k_list = [1, 8]
    per_problem = {
        "A": _mk_samples(2, 1),
        "B": _mk_samples(6, 3),
    }
    agg = aggregate_pass_at_k(per_problem, k_list, indicator_keys)
    meta = {"problem_set": "probe.jsonl", "goal": "fast"}
    md = render_report_md(agg, k_list, indicator_keys, meta)

    # header columns
    assert "pass@1" in md
    assert "pass@8" in md
    # every indicator has its own row
    for ind in indicator_keys:
        assert ind in md, ind
    # meta rendered
    assert "probe.jsonl" in md
    assert "**problems**: 2" in md
    # a known numeric cell shows up formatted to 3 decimals
    assert "0.500" in md  # correctness pass@1 macro

    # table separator has one cell per (indicator + each k) column
    sep_lines = [ln for ln in md.splitlines() if set(ln.replace("|", "")) <= set("- ")
                 and "-" in ln]
    assert sep_lines, "expected a markdown separator line"
    # len(k_list)+1 columns => that many '---' groups
    assert sep_lines[0].count("---") == len(k_list) + 1


# ---------------------------------------------------------------------------
# Consistency: trajectory_indicators keys match what main() builds.
# ---------------------------------------------------------------------------
def test_indicator_keys_consistent_with_trajectory_output():
    fast_thresholds = (1.0, 1.2)
    result = {"name": "p",
              "best": {"correct": True, "ast_compliant": True, "speedup": 1.3},
              "rounds": [_round(True)]}
    ind = trajectory_indicators(result, fast_thresholds)
    expected_keys = (["correctness", "correctness_functional"]
                     + [fast_at_key(x) for x in fast_thresholds])
    assert set(ind.keys()) == set(expected_keys)


# ---------------------------------------------------------------------------
# Plain-asserts runner (used when pytest is unavailable).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {fn.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed, {len(fns)} total")
    sys.exit(1 if failed else 0)
