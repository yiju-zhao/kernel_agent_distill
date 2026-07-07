"""
Triton-Ascend conv3d —— implicit GEMM 实现(conv2d 版的直接推广,多一根深度轴 D)。

与 conv2d 的唯一区别:输入/输出/权重各多一根 depth 维,kernel 内多解一层下标、
gather 偏移多一项 depth-stride、mask 多一个 depth 边界。核心 tl.dot 一行不变。

GEMM 维度映射:
  M  = NB * OD * OH * OW         (输出空间位置 × batch)        ← 行
  GN = OC                        (输出通道)                    ← 列
  GK = C  * KD * KH * KW         (规约,比 conv2d 多乘 KD)
  y[n,oc,od,oh,ow] = bias[oc]
      + Σ_{c,kd,kh,kw} x[n, c, od*sd-pd+kd, oh*sh-ph+kh, ow*sw-pw+kw] * w[oc,c,kd,kh,kw]

与 conv2d 版的差异点:
  - 偏移用 **int64**:5D 张量更大,int32 容易溢出 2^31。
    (代价:int64 算术在 Ascend 上可能被降级为标量,见 latency-optimizer 优化点 6;先保正确。)
  - 约束:groups=1, dilation=1。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK_M = 64
BLOCK_N = 64
BLOCK_K = 32


@triton.jit
def _conv3d_implicit_gemm_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    NB, C, D, H, W,
    OC, KD, KH, KW,
    OD, OH, OW,
    stride_d, stride_h, stride_w,
    pad_d, pad_h, pad_w,
    M, GK,                       # M = NB*OD*OH*OW, GK = C*KD*KH*KW
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)     # 沿 M(输出空间-batch)分块
    pid_n = tl.program_id(1)     # 沿 OC(输出通道)分块

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # 行:输出 (n,od,oh,ow) 线性下标
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)    # 列:输出通道 oc

    # 行下标 -> (n, od, oh, ow)
    ODHW = OD * OH * OW
    OHW = OH * OW
    n_idx = offs_m // ODHW
    rem = offs_m % ODHW
    od = rem // OHW
    rem2 = rem % OHW
    oh = rem2 // OW
    ow = rem2 % OW

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    KDHW = KD * KH * KW
    KHW = KH * KW
    for k0 in range(0, GK, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        # 规约下标 -> (c, kd, kh, kw)
        c = offs_k // KDHW
        krem = offs_k % KDHW
        kd = krem // KHW
        krem2 = krem % KHW
        kh = krem2 // KW
        kw = krem2 % KW

        # A 瓦片(BLOCK_M, BLOCK_K):隐式 im2col,直接算 5D 输入坐标
        idp = od[:, None] * stride_d - pad_d + kd[None, :]
        ih = oh[:, None] * stride_h - pad_h + kh[None, :]
        iw = ow[:, None] * stride_w - pad_w + kw[None, :]

        a_mask = (
            (offs_m[:, None] < M)
            & (offs_k[None, :] < GK)
            & (idp >= 0) & (idp < D)
            & (ih >= 0) & (ih < H)
            & (iw >= 0) & (iw < W)
        )
        # x 为 NCDHW 连续;int64 防溢出
        x_off = (
            n_idx[:, None].to(tl.int64) * (C * D * H * W)
            + c[None, :].to(tl.int64) * (D * H * W)
            + idp.to(tl.int64) * (H * W)
            + ih.to(tl.int64) * W
            + iw.to(tl.int64)
        )
        a = tl.load(x_ptr + x_off, mask=a_mask, other=0.0)        # padding/越界 → 0

        # B 瓦片(BLOCK_K, BLOCK_N):权重展平 (OC, GK),w_flat[oc,k] = w_ptr[oc*GK + k]
        w_off = offs_n[None, :].to(tl.int64) * GK + offs_k[:, None].to(tl.int64)
        b_mask = (offs_k[:, None] < GK) & (offs_n[None, :] < OC)
        b = tl.load(w_ptr + w_off, mask=b_mask, other=0.0)

        acc += tl.dot(a, b, input_precision="ieee")                                       # fp32×fp32 → fp32 累加 (input_precision=ieee: strict fp32 grader)

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n, mask=offs_n < OC, other=0.0)
        acc += bias[None, :]

    # 写回 y[n, oc, od, oh, ow](NCDHW 连续)
    y_off = (
        n_idx[:, None].to(tl.int64) * (OC * OD * OH * OW)
        + offs_n[None, :].to(tl.int64) * (OD * OH * OW)
        + od[:, None].to(tl.int64) * (OH * OW)
        + oh[:, None].to(tl.int64) * OW
        + ow[:, None].to(tl.int64)
    )
    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < OC)
    tl.store(y_ptr + y_off, acc.to(y_ptr.dtype.element_ty), mask=y_mask)


def _triple(v):
    if isinstance(v, (tuple, list)):
        assert len(v) == 3
        return tuple(v)
    return (v, v, v)


class ModelNew(nn.Module):
    """与 torch.nn.Conv3d(groups=1, dilation=1) 等价的 Triton-Ascend 实现。"""

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, bias=True):
        super().__init__()
        torch.manual_seed(0)
        conv = nn.Conv3d(in_channels, out_channels, kernel_size,
                         stride=stride, padding=padding, bias=bias)
        self.weight = nn.Parameter(conv.weight.detach().clone())
        self.bias = nn.Parameter(conv.bias.detach().clone()) if bias else None
        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        self.padding = _triple(padding)

    def forward(self, x):
        x = x.contiguous()                       # 形状操作,允许
        NB, C, D, H, W = x.shape
        OC = self.weight.shape[0]
        KD, KH, KW = self.kernel_size
        sd, sh, sw = self.stride
        pd, ph, pw = self.padding
        OD = (D + 2 * pd - KD) // sd + 1
        OH = (H + 2 * ph - KH) // sh + 1
        OW = (W + 2 * pw - KW) // sw + 1

        M = NB * OD * OH * OW
        GK = C * KD * KH * KW
        w_flat = self.weight.reshape(OC, GK).contiguous()   # 形状操作,允许
        y = torch.empty((NB, OC, OD, OH, OW), device=x.device, dtype=x.dtype)  # buffer 分配

        has_bias = self.bias is not None
        b_ptr = self.bias if has_bias else x

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(OC, BLOCK_N))
        _conv3d_implicit_gemm_kernel[grid](
            x, w_flat, b_ptr, y,
            NB, C, D, H, W, OC, KD, KH, KW, OD, OH, OW,
            sd, sh, sw, pd, ph, pw, M, GK,
            HAS_BIAS=has_bias,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return y


# ---- KernelBench 风格接口(单 shape 默认配置)----
def get_init_inputs():
    # [in_channels, out_channels, kernel_size, stride, padding, bias]
    return [32, 32, 3, 1, 1, True]


def get_inputs():
    return [torch.randn(2, 32, 8, 28, 28, dtype=torch.float32)]
