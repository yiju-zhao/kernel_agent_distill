import os, sys
sys.path.insert(0, os.environ["CLONE"])
import torch
from kernelgym.toolkit.kernelbench.correctness import outputs_diff

def test_diff_reports_max_abs_err():
    g = torch.ones(1000, dtype=torch.float32)
    a = g.clone(); a[7] += 5e-3
    d = outputs_diff(g, a)
    assert abs(d["max_abs_err"] - 5e-3) < 1e-4
    assert d["n_mismatch"] >= 1
    assert d["first_bad_index"] == 7

def test_diff_zero_when_equal():
    g = torch.randn(64)
    d = outputs_diff(g, g.clone())
    assert d["max_abs_err"] == 0.0 and d["n_mismatch"] == 0
