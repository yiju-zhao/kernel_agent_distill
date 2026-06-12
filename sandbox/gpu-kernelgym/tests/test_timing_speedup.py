"""Task A4: confirm CUDA profiler timing works + speedup-clip helper."""

import os
import sys
sys.path.insert(0, os.environ["CLONE"])

import torch
import pytest
from kernelgym.toolkit.kernelbench.profiling import measure_single


# Real signature:
#   measure_single(model, inputs, warmup, repeats, profile_name, device)
# Returns: Tuple[Optional[Dict[str, float]], Optional[float], float]
#            (operators, latency_ms, peak_memory_mb)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_profiler_returns_positive_time():
    device = torch.device("cuda", 0)
    m = torch.nn.Linear(256, 256).cuda().eval()
    x = [torch.randn(64, 256).cuda()]
    _ops, latency_ms, _mem = measure_single(
        m, x,
        warmup=2,
        repeats=10,
        profile_name="test_linear",
        device=device,
    )
    assert latency_ms is not None, "latency_ms should not be None"
    assert latency_ms > 0.0, f"Expected positive latency, got {latency_ms}"


def test_clip_helper():
    from kernelgym.toolkit.kernelbench.pipeline import clip_speedup
    assert clip_speedup(1331.0) == 3.0
    assert abs(clip_speedup(1.81) - 1.81) < 1e-6
