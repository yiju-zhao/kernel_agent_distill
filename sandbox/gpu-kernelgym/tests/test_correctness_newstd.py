import os, sys
sys.path.insert(0, os.environ["CLONE"])
import torch
from kernelgym.toolkit.kernelbench.correctness import get_allclose_tolerance, check_outputs_close

def test_dtype_tolerance_table():
    assert get_allclose_tolerance(torch.float32)[1] == 1e-5
    assert get_allclose_tolerance(torch.float16)[1] == 1e-3
    assert get_allclose_tolerance(torch.bfloat16)[1] == 1e-2

def test_fp32_one_pct_error_fails_now():
    a = torch.ones(1000, dtype=torch.float32)
    b = a + 5e-3
    assert check_outputs_close(a, b) is False

def test_close_fp32_passes():
    a = torch.randn(1000, dtype=torch.float32)
    assert check_outputs_close(a, a.clone()) is True

def test_multi_output_tuple():
    a = (torch.randn(8), torch.randn(8))
    b = (a[0].clone(), a[1].clone())
    assert check_outputs_close(a, b) is True
