import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.run_set import SYSTEM


def test_system_prompt_names_npu_failure_constraints():
    assert "nn.Conv" in SYSTEM
    assert "nn.Embedding" in SYSTEM
    assert "ModuleDict" in SYSTEM
    assert "65535" in SYSTEM or "65536" in SYSTEM
    assert "UB" in SYSTEM or "ub overflow" in SYSTEM.lower()
    assert "self-audit" in SYSTEM.lower() or "Before returning code" in SYSTEM
