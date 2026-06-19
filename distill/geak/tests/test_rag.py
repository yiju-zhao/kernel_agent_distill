import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from geak.rag import classify_reference_code, retrieve

def test_gemm_retrieves_matmul_template():
    out = retrieve("63_Gemm_ReLU_Divide")
    assert any("tl.dot" in t for t in out)          # matmul epilogue template present

def test_gemm_positional_max_templates_stays_name_based():
    out = retrieve("63_Gemm_ReLU_Divide", 1)
    assert len(out) == 1
    assert "tl.dot" in out[0]

def test_reference_code_without_known_ops_falls_back_to_name_templates():
    out = retrieve("63_Gemm_ReLU_Divide", reference_code="class Model: pass")
    assert any("tl.dot" in t for t in out)

def test_reference_code_templates_merge_with_name_templates():
    out = retrieve(
        "63_Gemm_ReLU_Divide",
        reference_code="import torch.nn.functional as F\ny = torch.matmul(x, w)\nreturn F.relu(y).div(2.0)",
    )
    assert any("tl.dot" in t for t in out)
    assert any("elementwise" in t.lower() for t in out)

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
    assert "oc_block" in joined
    assert "DILATION" in joined


def test_conv2d_template_includes_dilation_formula():
    ref = "import torch.nn.functional as F\nreturn F.conv2d(x, w, padding=1, dilation=2)\n"
    joined = "\n".join(retrieve("17_Conv2d_InstanceNorm_Divide", reference_code=ref))
    assert "DH" in joined and "DW" in joined
    assert "eff_kh" in joined and "eff_kw" in joined
    assert "kw * DW" in joined


def test_embedding_problem_uses_embedding_template():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        self.embedding = nn.Embedding(10, 64)\n"
    out = retrieve("1532", reference_code=ref)
    assert any("embedding_gather_kernel" in t for t in out)


def test_module_dict_problem_uses_unroll_template():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self, module_dict):\n        self.module_dict = nn.ModuleDict(module_dict)\n"
    out = retrieve("1420", reference_code=ref)
    assert any("ModuleDict unroll" in t for t in out)


def test_classifier_detects_functional_relu_as_elementwise():
    assert "elementwise" in classify_reference_code("import torch.nn.functional as F\nx = F.relu(x)")


def test_classifier_detects_torch_nn_functional_conv2d():
    ops = classify_reference_code("y = torch.nn.functional.conv2d(x, weight, bias)")
    assert "conv2d" in ops


def test_classifier_detects_nn_convtranspose2d():
    ops = classify_reference_code("self.deconv = nn.ConvTranspose2d(3, 4, 3)")
    assert "convtranspose2d" in ops


def test_classifier_detects_torch_nn_convtranspose1d():
    ops = classify_reference_code("self.deconv = torch.nn.ConvTranspose1d(3, 4, 3)")
    assert "convtranspose1d" in ops


def test_classifier_detects_functional_conv_transpose3d():
    ops = classify_reference_code("y = torch.nn.functional.conv_transpose3d(x, weight, bias)")
    assert "convtranspose3d" in ops


def test_classifier_detects_tensor_relu_method_as_elementwise():
    assert "elementwise" in classify_reference_code("return x.relu()")


def test_classifier_detects_common_arithmetic_and_activation_elementwise():
    refs = [
        "return torch.sigmoid(x)",
        "return F.gelu(x)",
        "return torch.nn.functional.silu(x)",
        "return x.add(y).mul(scale).div(2.0)",
        "return torch.exp(x) + torch.sqrt(y)",
    ]
    for ref in refs:
        assert "elementwise" in classify_reference_code(ref), ref
