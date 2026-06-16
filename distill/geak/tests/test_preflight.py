import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.preflight import check_kernel_code, make_preflight_verdict


def test_rejects_nn_conv_in_forward():
    code = '''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(3, 64, 3)
    def forward(self, x):
        return self.conv(x)
'''
    result = check_kernel_code(code)
    assert result["status"] == "failed"
    assert any("self.conv" in v["text"] for v in result["violations"])


def test_rejects_embedding_and_torch_compute():
    code = '''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 64)
    def forward(self, x):
        y = self.embedding(x)
        return torch.relu(y)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("self.embedding" in t for t in texts)
    assert any("torch.relu" in t for t in texts)


def test_rejects_from_torch_imported_compute_func():
    code = '''
from torch import relu
class ModelNew:
    def forward(self, x):
        return relu(x)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("relu" in t for t in texts)


def test_rejects_from_torch_nn_imported_constructor_alias():
    code = '''
from torch.nn import Conv1d as C
class ModelNew:
    def __init__(self):
        self.conv = C(3, 4, 3)
    def forward(self, x):
        return self.conv(x)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("C(" in t for t in texts)
    assert any("self.conv" in t for t in texts)


def test_rejects_from_torch_functional_imported_compute_alias():
    code = '''
from torch.nn.functional import conv1d as c
class ModelNew:
    def forward(self, x, w, b):
        return c(x, w, b)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("c(" in t for t in texts)


def test_rejects_nn_normalization_and_activation_modules_in_forward():
    code = '''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm1d(64)
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.norm(x))
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("self.norm" in t for t in texts)
    assert any("self.act" in t for t in texts)


def test_rejects_torch_nn_conv_in_forward():
    code = '''
import torch
class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(3, 4, 3)
    def forward(self, x):
        return self.conv(x)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("torch.nn.Conv1d" in t for t in texts)
    assert any("self.conv" in t for t in texts)


def test_rejects_direct_torch_nn_constructor_call():
    code = '''
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return torch.nn.ReLU()(x)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("torch.nn.ReLU" in t for t in texts)


def test_rejects_torch_exp_in_forward():
    code = '''
import torch
class ModelNew:
    def forward(self, x):
        return torch.exp(x)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("torch.exp" in t for t in texts)


def test_rejects_tensor_exp_method_in_forward():
    code = '''
class ModelNew:
    def forward(self, x):
        return x.exp()
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any(".exp" in t for t in texts)


def test_rejects_helper_torch_exp():
    code = '''
import torch
def helper(x):
    return torch.exp(x)
class ModelNew:
    def forward(self, x):
        return helper(x)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("torch.exp" in t for t in texts)


def test_rejects_helper_tensor_exp_and_mean_methods():
    code = '''
def helper(x):
    y = x.exp()
    return y.mean(dim=1)
class ModelNew:
    def forward(self, x):
        return helper(x)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any(".exp" in t for t in texts)
    assert any(".mean" in t for t in texts)


def test_rejects_matmul_operator_and_augassign():
    code = '''
class ModelNew:
    def forward(self, x, w):
        y = x @ w
        y @= w
        return y
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("x @ w" in t for t in texts)
    assert any("y @= w" in t for t in texts)


def test_rejects_functional_and_tensor_compute_methods():
    code = '''
import torch
import torch.nn.functional as F
class ModelNew:
    def forward(self, x, w, b):
        y = F.conv1d(x, w, b, padding=1)
        return y.mean(dim=1)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("F.conv1d" in t for t in texts)
    assert any(".mean" in t for t in texts)


def test_allows_parameter_allocation_and_shape_plumbing():
    code = '''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(64, 3, 3))
    def forward(self, x):
        n, c, w = x.shape
        out = torch.empty((n, 64, w - 2), device=x.device, dtype=x.dtype)
        return out
'''
    result = check_kernel_code(code)
    assert result == {"status": "passed", "violations": []}


def test_allows_torch_empty_after_bare_dotted_import():
    code = '''
import torch
import torch.nn.functional
class ModelNew:
    def forward(self, x):
        return torch.empty((1,), device=x.device, dtype=x.dtype)
'''
    result = check_kernel_code(code)
    assert result == {"status": "passed", "violations": []}


def test_allows_triton_compute_calls():
    code = '''
import triton
import triton.language as tl
@triton.jit
def kernel(x, y):
    values = tl.exp(x)
    reduced = tl.max(values, axis=0)
    summed = tl.sum(reduced, axis=0)
    tl.store(y, summed)
class ModelNew:
    def forward(self, x):
        return x
'''
    result = check_kernel_code(code)
    assert result == {"status": "passed", "violations": []}


def test_allows_math_utility_calls():
    code = '''
import math
BLOCK = math.sqrt(64)
class ModelNew:
    def forward(self, x):
        return x
'''
    result = check_kernel_code(code)
    assert result == {"status": "passed", "violations": []}


def test_allows_torch_cuda_utility_call():
    code = '''
import torch
CUDA_AVAILABLE = torch.cuda.is_available()
class ModelNew:
    def forward(self, x):
        return x
'''
    result = check_kernel_code(code)
    assert result == {"status": "passed", "violations": []}


def test_allows_torch_no_grad_utility_call():
    code = '''
import torch
def helper(x):
    with torch.no_grad():
        return x
class ModelNew:
    def forward(self, x):
        return helper(x)
'''
    result = check_kernel_code(code)
    assert result == {"status": "passed", "violations": []}


def test_preflight_verdict_shape():
    result = {"status": "failed", "violations": [{"line": 7, "text": "self.conv(x)"}]}
    verdict = make_preflight_verdict(result)
    assert verdict == {
        "correct": False,
        "ast_compliant": False,
        "speedup": None,
        "compiled": None,
        "decoy_kernel": True,
        "error_message": "Static preflight rejected forbidden compute: line 7: self.conv(x)",
        "diff": None,
        "ast_violations": ["line 7: self.conv(x)"],
        "raw": None,
    }


def test_preflight_verdict_requires_failed_result():
    with pytest.raises(ValueError, match="requires a failed preflight result"):
        make_preflight_verdict({"status": "passed", "violations": []})
