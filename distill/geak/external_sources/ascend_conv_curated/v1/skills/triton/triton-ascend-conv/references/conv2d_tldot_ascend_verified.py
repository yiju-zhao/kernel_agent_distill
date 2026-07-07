# VERIFIED conv2d template (implicit GEMM via tl.dot) for Ascend910_9362.
#
# Provenance: derived + verified on GB10 (Triton 3.5.1) against torch at the CN
# grader tolerance (rtol=1.220703125e-4, atol=1e-5, true FP32), then confirmed on
# the CN Ascend NPU via the relay: compiled=True, correct=True, 5/5 trials,
# pure-Triton (2026-07-02). This is the exact recipe that earlier agent attempts
# (0/67) kept getting wrong.
#
# The THREE ingredients that make it correct on Ascend:
#   1. Correct implicit-GEMM index decode: M=OC, N=batch*OH*OW, K=IC*R*S;
#      per N-lane -> (batch, oh, ow); per K-lane -> (c, r, s); ih = oh*stride - pad + r.
#   2. input_precision="ieee" on tl.dot  <-- MANDATORY. Default tl.dot uses TF32
#      (~1e-3 err) and FAILS the tight FP32 grader. IEEE forces true FP32.
#   3. OOB address clamping (tl.where(in_bounds, idx, 0)) + value masking, so padding
#      lanes never form illegal addresses (avoids 507xxx aicore faults).
#
# CAVEAT (speed): IEEE-FP32 on the Ascend Cube unit is SLOW (this untuned 32x64x32
# tiling ran ~40ms on a tiny conv and times out on large ones). It is CORRECT-FIRST.
# To go fast you must tune tiling within the UB budget (see hw-ascend910-9362.md) and
# explore a precision scheme that survives rtol=1.22e-4 at Cube speed (e.g. tf32x3).
import torch
import triton
import triton.language as tl


@triton.jit
def _conv2d_gemm_kernel(
    x_ptr, w_ptr, y_ptr,
    N, C, H, W, K, OH, OW, R, S,
    stride_h, stride_w, pad_h, pad_w,
    GEMM_M, GEMM_N, GEMM_K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < GEMM_M
    n_mask = offs_n < GEMM_N

    n_safe = tl.where(n_mask, offs_n, 0)
    n_b = n_safe // (OH * OW)
    n_hw = n_safe % (OH * OW)
    n_oh = n_hw // OW
    n_ow = n_hw % OW

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, GEMM_K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < GEMM_K
        k_safe = tl.where(k_mask, offs_k, 0)
        c_idx = k_safe // (R * S)
        rs = k_safe % (R * S)
        r_idx = rs // S
        s_idx = rs % S

        w_ptrs = w_ptr + offs_m[:, None] * GEMM_K + offs_k[None, :]
        w_tile = tl.load(w_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

        ih = n_oh[None, :] * stride_h - pad_h + r_idx[:, None]
        iw = n_ow[None, :] * stride_w - pad_w + s_idx[:, None]
        in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        ih_c = tl.where(in_bounds, ih, 0)
        iw_c = tl.where(in_bounds, iw, 0)
        x_ptrs = (x_ptr + n_b[None, :] * (C * H * W) + c_idx[:, None] * (H * W)
                  + ih_c * W + iw_c)
        x_tile = tl.load(x_ptrs, mask=in_bounds & k_mask[:, None] & n_mask[None, :], other=0.0)

        acc += tl.dot(w_tile, x_tile, input_precision="ieee")  # IEEE FP32 — required for the grader

    y_ptrs = (y_ptr + n_b[None, :] * (K * OH * OW) + offs_m[:, None] * (OH * OW)
              + n_oh[None, :] * OW + n_ow[None, :])
    tl.store(y_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def conv2d_triton(x, w, stride=1, pad=0):
    x = x.contiguous(); w = w.contiguous()
    N, C, H, W = x.shape
    K, _, R, S = w.shape
    OH = (H + 2 * pad - R) // stride + 1
    OW = (W + 2 * pad - S) // stride + 1
    y = torch.empty((N, K, OH, OW), device=x.device, dtype=torch.float32)
    GEMM_M, GEMM_N, GEMM_K = K, N * OH * OW, C * R * S
    BLOCK_M, BLOCK_N, BLOCK_K = 32, 64, 32
    grid = (triton.cdiv(GEMM_M, BLOCK_M), triton.cdiv(GEMM_N, BLOCK_N))
    _conv2d_gemm_kernel[grid](x, w, y, N, C, H, W, K, OH, OW, R, S,
                              stride, stride, pad, pad, GEMM_M, GEMM_N, GEMM_K,
                              BLOCK_M, BLOCK_N, BLOCK_K)
    return y
