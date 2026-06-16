import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from geak.rag import retrieve

def test_gemm_retrieves_matmul_template():
    out = retrieve("63_Gemm_ReLU_Divide")
    assert any("tl.dot" in t for t in out)          # matmul epilogue template present

def test_gemm_positional_max_templates_stays_name_based():
    out = retrieve("63_Gemm_ReLU_Divide", 1)
    assert len(out) == 1
    assert "tl.dot" in out[0]

def test_matmul_retrieves_matmul_template():
    out = retrieve("29_Matmul_Mish_Mish")
    assert any("tl.dot" in t for t in out)

def test_unknown_returns_list():
    out = retrieve("999_Nonexistent_Op")
    assert isinstance(out, list)                     # never crashes; may be empty/generic

def test_conv_retrieves_conv_skeleton():
    # both ConvTranspose and plain Conv2d must surface the pure-Triton conv reference
    for name in ("100_ConvTranspose3d_Clamp_Min_Divide", "17_Conv2d_InstanceNorm_Divide"):
        out = retrieve(name)
        assert any("conv2d_kernel" in t for t in out), name      # conv skeleton present
        assert any("tl.dot" in t for t in out), name             # + matmul (im2col) reference


def test_numeric_conv1d_problem_uses_reference_code():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        self.conv1d = nn.Conv1d(3, 64, 3)\n"
    out = retrieve("173", reference_code=ref)
    joined = "\n".join(out)
    assert "Conv1d template" in joined
    assert "Ascend Triton gotchas" in joined


def test_embedding_problem_uses_embedding_template():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        self.embedding = nn.Embedding(10, 64)\n"
    out = retrieve("1532", reference_code=ref)
    assert any("embedding_gather_kernel" in t for t in out)


def test_module_dict_problem_uses_unroll_template():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self, module_dict):\n        self.module_dict = nn.ModuleDict(module_dict)\n"
    out = retrieve("1420", reference_code=ref)
    assert any("ModuleDict unroll" in t for t in out)
