# Pattern: tiled GEMM with fused epilogue using tl.dot (adapted from Triton matmul tutorial)
import triton
import triton.language as tl

@triton.jit
def matmul_epilogue_kernel(
    A, B, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Tiled matmul C = A @ B with a fused elementwise epilogue (e.g. ReLU / scale / add).
    Tile over M and N; reduce along K using tl.dot."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    # Accumulator in float32 regardless of input dtype
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(A + rm[:, None] * stride_am + (k * BLOCK_K + rk)[None, :] * stride_ak,
                    mask=(rm[:, None] < M) & ((k * BLOCK_K + rk)[None, :] < K), other=0.0)
        b = tl.load(B + (k * BLOCK_K + rk)[:, None] * stride_bk + rn[None, :] * stride_bn,
                    mask=((k * BLOCK_K + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)  # tl.dot: core tiled matmul accumulation

    # Fused epilogue: ReLU (replace with your desired operation)
    acc = tl.maximum(acc, 0.0)

    tl.store(C + rm[:, None] * stride_cm + rn[None, :] * stride_cn,
             acc.to(tl.float32),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def matmul_with_relu(a, b):
    """Launch wrapper: C = ReLU(a @ b). a: (M,K), b: (K,N) float32."""
    import torch
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_epilogue_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return c
