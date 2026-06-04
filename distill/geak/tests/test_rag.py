import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from geak.rag import retrieve

def test_gemm_retrieves_matmul_template():
    out = retrieve("63_Gemm_ReLU_Divide")
    assert any("tl.dot" in t for t in out)          # matmul epilogue template present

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
