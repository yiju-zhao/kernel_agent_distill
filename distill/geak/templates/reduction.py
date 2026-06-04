# Pattern: row-wise reduction (sum/mean/max) using tl.sum / tl.max
import triton
import triton.language as tl

@triton.jit
def row_sum_kernel(X, Out, M, N, stride_xm, BLOCK_N: tl.constexpr):
    """Row-wise sum: Out[m] = sum(X[m, :])."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * stride_xm + cols, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    tl.store(Out + row, s)


@triton.jit
def row_max_kernel(X, Out, M, N, stride_xm, BLOCK_N: tl.constexpr):
    """Row-wise max: Out[m] = max(X[m, :])."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * stride_xm + cols, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    tl.store(Out + row, m)


def row_sum(x):
    """x: (M, N) float32 -> out: (M,) float32."""
    import torch
    M, N = x.shape
    out = torch.empty(M, device=x.device, dtype=x.dtype)
    BLOCK_N = triton.next_power_of_2(N)
    row_sum_kernel[(M,)](x, out, M, N, x.stride(0), BLOCK_N=BLOCK_N)
    return out
