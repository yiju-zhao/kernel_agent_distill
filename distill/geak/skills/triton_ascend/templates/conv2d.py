# Conv2d template for Ascend NPU. Keep grid axes below 65535 and reduce BLOCK_W on UB overflow.
# Pattern: pure-Triton 2D convolution (direct, output-stationary). NO torch conv anywhere.
# Each program computes a BLOCK_W-wide strip of one output row for a fixed (n, oc), and
# accumulates over the input channels and the kernel window with boundary masking for
# stride/padding/dilation. This is the canonical "every operator is a real @triton.jit kernel" form
# the strict gate requires.
#
# Adapting this:
#   * Conv2d           -> use as-is (set stride/padding/dilation; fuse bias/activation in the epilogue).
#   * ConvTranspose2d  -> same gather skeleton, but the input<->output index map is inverted:
#                         for each output pixel sum the input pixels that scatter onto it, i.e.
#                         ih = (oh + PH - kh) and require (oh + PH - kh) % SH == 0 then divide by SH
#                         (with a bounds mask). Weight is indexed [ic, oc, kh, kw].
#   * Conv3d / ...3d   -> add a kd loop and a depth program_id dimension.
#   * Large IC*KH*KW   -> reformulate as im2col + tiled tl.dot using the matmul_epilogue.py
#                         pattern (gather the patch matrix in a Triton kernel, never torch.unfold).
# Fuse any following elementwise op (clamp/min/divide/activation) into the epilogue below.
import triton
import triton.language as tl


@triton.jit
def conv2d_kernel(
    X, W, B, Y,
    N, IC, IH, IW,
    OC, OH, OW,
    KH, KW, SH, SW, PH, PW, DH, DW,
    stride_xn, stride_xc, stride_xh, stride_xw,
    stride_wo, stride_wc, stride_wh, stride_ww,
    stride_yn, stride_yc, stride_yh, stride_yw,
    HAS_BIAS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_no = tl.program_id(0)        # flattened (n, oc)
    oh = tl.program_id(1)            # one output row
    pid_ow = tl.program_id(2)        # tile of output columns
    n = pid_no // OC
    oc = pid_no % OC

    ow = pid_ow * BLOCK_W + tl.arange(0, BLOCK_W)
    ow_mask = ow < OW

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ic in range(0, IC):
        for kh in range(0, KH):
            ih = oh * SH + kh * DH - PH
            ih_ok = (ih >= 0) & (ih < IH)
            for kw in range(0, KW):
                iw = ow * SW + kw * DW - PW
                mask = ih_ok & (iw >= 0) & (iw < IW) & ow_mask
                x = tl.load(
                    X + n * stride_xn + ic * stride_xc + ih * stride_xh + iw * stride_xw,
                    mask=mask, other=0.0,
                )
                w = tl.load(W + oc * stride_wo + ic * stride_wc + kh * stride_wh + kw * stride_ww)
                acc += x * w

    if HAS_BIAS:
        acc += tl.load(B + oc)

    # --- fused epilogue goes here (e.g. acc = tl.maximum(acc, 0.0) for ReLU) ---

    tl.store(
        Y + n * stride_yn + oc * stride_yc + oh * stride_yh + ow * stride_yw,
        acc, mask=ow_mask,
    )


def conv2d(x, w, bias=None, stride=1, padding=0, dilation=1):
    """Pure-Triton conv2d. x:(N,IC,IH,IW) w:(OC,IC,KH,KW) bias:(OC,) -> (N,OC,OH,OW), fp32."""
    import torch
    SH = SW = stride if isinstance(stride, int) else stride[0]
    PH = PW = padding if isinstance(padding, int) else padding[0]
    DH = DW = dilation if isinstance(dilation, int) else dilation[0]
    N, IC, IH, IW = x.shape
    OC, _, KH, KW = w.shape
    eff_kh = DH * (KH - 1) + 1
    eff_kw = DW * (KW - 1) + 1
    OH = (IH + 2 * PH - eff_kh) // SH + 1
    OW = (IW + 2 * PW - eff_kw) // SW + 1
    y = torch.empty((N, OC, OH, OW), device=x.device, dtype=torch.float32)
    b = bias if bias is not None else x  # dummy ptr when no bias
    BLOCK_W = 64
    grid = (N * OC, OH, triton.cdiv(OW, BLOCK_W))
    conv2d_kernel[grid](
        x, w, b, y,
        N, IC, IH, IW, OC, OH, OW,
        KH, KW, SH, SW, PH, PW, DH, DW,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        w.stride(0), w.stride(1), w.stride(2), w.stride(3),
        y.stride(0), y.stride(1), y.stride(2), y.stride(3),
        HAS_BIAS=bias is not None,
        BLOCK_W=BLOCK_W,
    )
    return y
