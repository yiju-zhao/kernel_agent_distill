import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.run_set import SYSTEM


def test_system_prompt_names_npu_failure_constraints():
    assert "Triton-Ascend" in SYSTEM
    assert "Forbidden compute" in SYSTEM
    assert "Triton gather kernel" in SYSTEM
    assert "unroll known modules" in SYSTEM
    assert "stride, padding, dilation, bias" in SYSTEM
    assert "grid dimension below 65536" in SYSTEM
    assert "no Python for/while loops over tensor data" in SYSTEM
    assert "nn.Module calls" not in SYSTEM
    assert "nn.Module submodules for compute" in SYSTEM
    assert "super().__init__()" in SYSTEM
    assert "UB" in SYSTEM or "ub overflow" in SYSTEM.lower()
    assert "self-audit" in SYSTEM.lower() or "Before returning code" in SYSTEM


def test_system_prompt_conv_policy():
    # final learned policy: vector-FMA default + folded grid; tl.dot only small conv1d w/ ieee
    low = SYSTEM.lower()
    assert "vector" in low and "fma" in low                 # vector FMA default
    assert "fold" in low                                    # folded grid (no dim > 65535)
    assert "ieee" in low and "input_precision" in low       # tl.dot must force fp32
    assert "fp16" in low                                    # name the fp16 trap
    assert "boundary" in low                                # boundary-bug signature
