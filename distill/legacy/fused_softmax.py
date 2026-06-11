"""Fused softmax in Triton.

Computes a numerically-stable softmax over the last dimension of a 2D tensor,
reading each row from DRAM exactly once and writing it back once. A naive
PyTorch softmax materialises several intermediate tensors (max, exp, sum, div),
each a full round-trip to global memory; fusing the whole reduction into one
kernel makes the op memory-bandwidth optimal.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    output_ptr,            # *Pointer* to output matrix
    input_ptr,             # *Pointer* to input matrix
    input_row_stride,      # elements to skip to advance one row in the input
    output_row_stride,     # elements to skip to advance one row in the output
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,   # padded row width (power of two >= n_cols)
    num_stages: tl.constexpr,   # software-pipeline depth for the row loop
):
    # Persistent kernel: launch a fixed pool of programs and let each one
    # stride over multiple rows. This keeps every SM busy without paying the
    # launch overhead of one program per row when n_rows is huge.
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # --- load one row into SRAM -----------------------------------------
        row_ptrs = input_ptr + row_idx * input_row_stride + col_offsets
        mask = col_offsets < n_cols
        # Out-of-bounds lanes get -inf so they never win the max and contribute
        # exp(-inf) = 0 to the sum.
        row = tl.load(row_ptrs, mask=mask, other=-float("inf"))

        # --- the softmax itself, entirely in registers/SRAM -----------------
        row_minus_max = row - tl.max(row, axis=0)      # numerical-stability shift
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator

        # --- write the row back ---------------------------------------------
        out_ptrs = output_ptr + row_idx * output_row_stride + col_offsets
        tl.store(out_ptrs, softmax_output, mask=mask)


def _device_num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Row-wise softmax of a 2D CUDA tensor, computed with a fused Triton kernel."""
    assert x.dim() == 2, "expected a 2D (rows, cols) tensor"
    assert x.is_cuda, "input must live on a CUDA device"
    n_rows, n_cols = x.shape

    # Each row must fit in one block, so round the column count up to a power
    # of two. Columns past n_cols are masked off.
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # More warps for wider rows so the in-block reduction has enough threads.
    num_warps = 8 if BLOCK_SIZE >= 4096 else 4 if BLOCK_SIZE >= 2048 else 2
    # Deeper pipelining only pays off when rows are large enough to hide latency.
    num_stages = 4 if n_cols >= 1024 else 2

    y = torch.empty_like(x)

    # Size the persistent program pool to the GPU, capped by the row count.
    num_programs = min(n_rows, _device_num_sms(x.device) * 32)
    grid = (num_programs,)

    softmax_kernel[grid](
        y, x,
        x.stride(0), y.stride(0),
        n_rows, n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_stages=num_stages,
        num_warps=num_warps,
    )
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda"

    # --- correctness: match torch.softmax across a range of shapes ----------
    for shape in [(1, 1), (17, 1), (781, 256), (1024, 1999), (4096, 4096)]:
        x = torch.randn(*shape, device=device, dtype=torch.float32)
        got = softmax(x)
        want = torch.softmax(x, axis=1)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
        print(f"ok  shape={shape}")
    print("all correctness checks passed\n")

    # --- quick bandwidth-style benchmark vs torch ---------------------------
    x = torch.randn(8192, 8192, device=device, dtype=torch.float32)

    def bench(fn):
        for _ in range(10):          # warmup
            fn(x)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(50):
            fn(x)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 50          # ms / iter

    # softmax reads numel and writes numel elements -> 2 * bytes of DRAM traffic.
    gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-6 / ms
    t_triton = bench(softmax)
    t_torch = bench(lambda t: torch.softmax(t, axis=1))
    print(f"triton: {t_triton:.3f} ms  ({gbps(t_triton):.0f} GB/s)")
    print(f"torch : {t_torch:.3f} ms  ({gbps(t_torch):.0f} GB/s)")
