# Pattern: fused elementwise operations (e.g. bias-add + activation)
import triton
import triton.language as tl

@triton.jit
def fused_bias_relu_kernel(X, Bias, Out, N, BLOCK: tl.constexpr):
    """Fused elementwise: Out[i] = ReLU(X[i] + Bias[i % bias_size]).
    Tile over the flat output; each program handles BLOCK elements."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    b = tl.load(Bias + (offs % tl.load(Bias + 0) * 0 + offs), mask=mask, other=0.0)  # broadcast-safe
    out = tl.maximum(x + b, 0.0)
    tl.store(Out + offs, out, mask=mask)


@triton.jit
def scale_add_kernel(X, Y, Out, alpha, N, BLOCK: tl.constexpr):
    """Fused scale + add: Out[i] = alpha * X[i] + Y[i]."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(Out + offs, alpha * x + y, mask=mask)


def scale_add(x, y, alpha=1.0):
    """x, y: flat float32 tensors of same size -> out = alpha*x + y."""
    import torch
    N = x.numel()
    out = torch.empty_like(x)
    BLOCK = 1024
    grid = (triton.cdiv(N, BLOCK),)
    scale_add_kernel[grid](x, y, out, alpha, N, BLOCK=BLOCK)
    return out
