# Embedding template: replace nn.Embedding with a Triton gather.
@triton.jit
def embedding_gather_kernel(Ids, Weight, Out, M, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    ids = tl.load(Ids + m, mask=m < M, other=0)
    vals = tl.load(Weight + ids[:, None] * D + d[None, :], mask=(m[:, None] < M) & (d[None, :] < D), other=0.0)
    tl.store(Out + m[:, None] * D + d[None, :], vals, mask=(m[:, None] < M) & (d[None, :] < D))
