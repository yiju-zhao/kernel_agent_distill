# Conv1d template: pure Triton, no nn.Conv1d call in forward.
# Use a grid shaped as (N, ceil(OC / BLOCK_OC), ceil(OW / BLOCK_OW))
# and keep each dimension below 65535. Output width:
# OW = floor((W_IN + 2 * PAD - DILATION * (KW - 1) - 1) / STRIDE) + 1.
@triton.jit
def conv1d_kernel(X, W, B, Y, W_IN, OW, IC: tl.constexpr, OC: tl.constexpr, KW: tl.constexpr, STRIDE: tl.constexpr, PAD: tl.constexpr, DILATION: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_OC: tl.constexpr, BLOCK_OW: tl.constexpr):
    n = tl.program_id(0)
    oc_block = tl.program_id(1)
    ow_block = tl.program_id(2)
    oc = oc_block * BLOCK_OC + tl.arange(0, BLOCK_OC)
    ow = ow_block * BLOCK_OW + tl.arange(0, BLOCK_OW)
    acc = tl.zeros((BLOCK_OC, BLOCK_OW), dtype=tl.float32)
    for ic in tl.static_range(0, IC):
        for kw in tl.static_range(0, KW):
            iw = ow * STRIDE + kw * DILATION - PAD
            iw_mask = (iw >= 0) & (iw < W_IN) & (ow < OW)
            x = tl.load(X + n * IC * W_IN + ic * W_IN + iw, mask=iw_mask, other=0.0)
            w = tl.load(W + oc * IC * KW + ic * KW + kw, mask=oc < OC, other=0.0)
            acc += w[:, None] * x[None, :]
    if HAS_BIAS:
        b = tl.load(B + oc, mask=oc < OC, other=0.0)
        acc += b[:, None]
    tl.store(Y + n * OC * OW + oc[:, None] * OW + ow[None, :], acc, mask=(oc[:, None] < OC) & (ow[None, :] < OW))
