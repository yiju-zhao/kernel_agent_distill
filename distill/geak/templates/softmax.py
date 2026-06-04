# Pattern: online-safe row-wise softmax (numerically stable)
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(X, Out, M, N, stride_xm, stride_om, BLOCK_N: tl.constexpr):
    """Online numerically-stable softmax: Out[m,:] = softmax(X[m,:]).
    Uses tl.max + tl.sum for the online safe two-pass trick in one tile."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X + row * stride_xm + cols, mask=mask, other=float('-inf'))

    # 1. shift by row max for numerical stability
    x_max = tl.max(x, axis=0)
    x = x - x_max

    # 2. exp + normalize
    exp_x = tl.exp(x)
    exp_x = tl.where(mask, exp_x, 0.0)
    denom = tl.sum(exp_x, axis=0)
    out = exp_x / denom

    tl.store(Out + row * stride_om + cols, out, mask=mask)


def softmax(x):
    """x: (M, N) float32 -> out: (M, N) float32."""
    import torch
    M, N = x.shape
    out = torch.empty_like(x)
    BLOCK_N = triton.next_power_of_2(N)
    softmax_kernel[(M,)](x, out, M, N, x.stride(0), out.stride(0), BLOCK_N=BLOCK_N)
    return out
