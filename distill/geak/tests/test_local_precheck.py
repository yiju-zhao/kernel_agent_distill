import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("local precheck needs a GPU (GB10)", allow_module_level=True)
pytest.importorskip("triton")

from geak.local_precheck import local_correctness

REF = r'''
import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
    def forward(self, x):
        return self.conv(x)
def get_inputs():
    return [torch.randn(2, 3, 16, 16, device='npu')]
def get_init_inputs():
    return [3, 8, 3, 1, 1]
'''

# A correct tl.dot implicit-GEMM conv2d (verified). `IN_BOUNDS_ALL` toggles a
# deliberate boundary bug (replicate-pad instead of zero-pad -> wrong only at edges).
_KERNEL_TMPL = r'''
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr, w_ptr, y_ptr, N, C, H, W, K, OH, OW, R, S,
       stride_h, stride_w, pad_h, pad_w, GEMM_M, GEMM_N, GEMM_K,
       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    offs_m = pid_m*BLOCK_M + tl.arange(0, BLOCK_M); offs_n = pid_n*BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < GEMM_M; n_mask = offs_n < GEMM_N
    n_safe = tl.where(n_mask, offs_n, 0)
    n_b = n_safe//(OH*OW); n_hw = n_safe%(OH*OW); n_oh = n_hw//OW; n_ow = n_hw%OW
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, GEMM_K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K); k_mask = offs_k < GEMM_K
        k_safe = tl.where(k_mask, offs_k, 0)
        c_idx = k_safe//(R*S); rs = k_safe%(R*S); r_idx = rs//S; s_idx = rs%S
        w = tl.load(w_ptr + offs_m[:, None]*GEMM_K + offs_k[None, :], mask=m_mask[:, None]&k_mask[None, :], other=0.0)
        ih = n_oh[None, :]*stride_h - pad_h + r_idx[:, None]; iw = n_ow[None, :]*stride_w - pad_w + s_idx[:, None]
        in_bounds = (ih>=0)&(ih<H)&(iw>=0)&(iw<W)
        ihc = tl.where(in_bounds, ih, 0); iwc = tl.where(in_bounds, iw, 0)
        xp = x_ptr + n_b[None, :]*(C*H*W) + c_idx[:, None]*(H*W) + ihc*W + iwc
        vmask = (in_bounds | IN_BOUNDS_ALL) & k_mask[:, None] & n_mask[None, :]
        x = tl.load(xp, mask=vmask, other=0.0)
        acc += tl.dot(w, x, input_precision="ieee")
    yp = y_ptr + n_b[None, :]*(K*OH*OW) + offs_m[:, None]*(OH*OW) + n_oh[None, :]*OW + n_ow[None, :]
    tl.store(yp, acc, mask=m_mask[:, None]&n_mask[None, :])

class _W(nn.Module):
    def __init__(self, oc, ic, k):
        super().__init__(); self.weight = nn.Parameter(torch.empty(oc, ic, k, k))
        torch.nn.init.kaiming_uniform_(self.weight, a=5**0.5)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__(); self.stride=stride; self.padding=padding
        self.conv = _W(out_channels, in_channels, kernel_size)
    def forward(self, x):
        x = x.contiguous(); w = self.conv.weight.contiguous()
        N, C, H, W = x.shape; K, _, R, S = w.shape
        OH = (H+2*self.padding-R)//self.stride+1; OW = (W+2*self.padding-S)//self.stride+1
        y = torch.empty((N, K, OH, OW), device=x.device, dtype=torch.float32)
        GM, GN, GK = K, N*OH*OW, C*R*S
        grid = (triton.cdiv(GM, 32), triton.cdiv(GN, 64))
        _k[grid](x, w, y, N, C, H, W, K, OH, OW, R, S, self.stride, self.stride,
                 self.padding, self.padding, GM, GN, GK, 32, 64, 32)
        return y
'''

GOOD = _KERNEL_TMPL.replace("IN_BOUNDS_ALL", "False")
BOUNDARY_BUG = _KERNEL_TMPL.replace("IN_BOUNDS_ALL", "True")  # replicate-pad: wrong only at edges
ZERO = r'''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__(); self.stride=stride; self.padding=padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
    def forward(self, x):
        N, C, H, W = x.shape; OC = self.conv.weight.shape[0]
        OH = (H+2*self.padding-self.conv.kernel_size[0])//self.stride+1
        OW = (W+2*self.padding-self.conv.kernel_size[1])//self.stride+1
        return torch.zeros((N, OC, OH, OW), device=x.device, dtype=x.dtype)
'''


def test_local_correct_kernel_passes():
    v = local_correctness(REF, GOOD, entry_point="Model")
    assert v["compiled"] is True
    assert v["correct"] is True
    assert v["pass_rate"] >= 99.99


def test_local_detects_wrong_kernel():
    v = local_correctness(REF, ZERO, entry_point="Model")
    assert v["correct"] is False
    assert v["pass_rate"] < 50.0
    assert v.get("error_message")


def test_local_localizes_boundary_bug():
    v = local_correctness(REF, BOUNDARY_BUG, entry_point="Model")
    assert v["correct"] is False
    # replicate-pad error is confined to the halo ring -> mostly-correct + high boundary fraction
    assert v["pass_rate"] > 60.0
    assert v.get("boundary_fraction", 0) >= 0.9
    assert "boundary" in (v.get("error_message") or "").lower()


def test_gated_eval_skips_ascend_on_local_fail():
    from geak.local_precheck import make_local_gated_eval
    calls = {"n": 0}
    def fake_ascend(ref, code, task_id, entry_point="Model", reference_backend="pytorch"):
        calls["n"] += 1
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 0.5}
    gated = make_local_gated_eval(fake_ascend)
    v = gated(REF, ZERO, "t1", "Model")   # locally wrong -> must NOT hit Ascend
    assert calls["n"] == 0
    assert v["correct"] is False
    assert v["failure_category"] == "local_precheck_fail"


def test_gated_eval_ships_locally_correct_to_ascend():
    from geak.local_precheck import make_local_gated_eval
    calls = {"n": 0}
    def fake_ascend(ref, code, task_id, entry_point="Model", reference_backend="pytorch"):
        calls["n"] += 1
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 0.5}
    gated = make_local_gated_eval(fake_ascend)
    v = gated(REF, GOOD, "t2", "Model")   # locally correct -> confirm on Ascend
    assert calls["n"] == 1
    assert v["speedup"] == 0.5


def test_gated_eval_ships_borderline_correct_to_ascend():
    # 99.99% (fp32 accumulation-order rounding, not exact allclose) must NOT be blocked
    # locally — let the real Ascend grader decide (CUDA rounding != Ascend rounding).
    from geak.local_precheck import make_local_gated_eval
    calls = {"n": 0}
    def fake(ref, code, tid, ep="Model", rb="pytorch"):
        calls["n"] += 1
        return {"correct": True, "speedup": 0.3}
    def checker(ref, code, ep):
        return {"compiled": True, "correct": False, "pass_rate": 99.995,
                "error_message": "local mismatch: pass_rate=99.995%"}
    gated = make_local_gated_eval(fake, checker=checker)
    gated("r", "k", "t", "Model")
    assert calls["n"] == 1  # borderline -> ship to Ascend


def test_gated_eval_blocks_clearly_wrong():
    from geak.local_precheck import make_local_gated_eval
    calls = {"n": 0}
    def fake(ref, code, tid, ep="Model", rb="pytorch"):
        calls["n"] += 1
        return {"correct": True}
    def checker(ref, code, ep):
        return {"compiled": True, "correct": False, "pass_rate": 45.0, "error_message": "x"}
    gated = make_local_gated_eval(fake, checker=checker)
    v = gated("r", "k", "t", "Model")
    assert calls["n"] == 0
    assert v["failure_category"] == "local_precheck_fail"


def test_gated_eval_force_vector_rejects_tldot():
    from geak.local_precheck import make_local_gated_eval
    calls = {"n": 0}
    def fake(ref, code, tid, ep="Model", rb="pytorch"):
        calls["n"] += 1
        return {"correct": True}
    def checker(ref, code, ep):
        calls["n"] += 100  # must NOT run (static reject before any eval)
        return {"correct": True, "pass_rate": 100.0}
    gated = make_local_gated_eval(fake, checker=checker, force_vector=True)
    v = gated("ref", "    acc += tl.dot(a, b)\n", "t", "Model")
    assert calls["n"] == 0
    assert v["failure_category"] == "tldot_forbidden"
    assert "vector" in v["error_message"].lower()


def test_gated_eval_force_vector_allows_vector_kernel():
    from geak.local_precheck import make_local_gated_eval
    calls = {"n": 0}
    def fake(ref, code, tid, ep="Model", rb="pytorch"):
        calls["n"] += 1
        return {"correct": True, "speedup": 0.1}
    def checker(ref, code, ep):
        return {"correct": True, "pass_rate": 100.0}
    gated = make_local_gated_eval(fake, checker=checker, force_vector=True)
    v = gated("ref", "    acc += w[:, None] * x[None, :]\n", "t", "Model")  # vector, no tl.dot
    assert calls["n"] == 1
