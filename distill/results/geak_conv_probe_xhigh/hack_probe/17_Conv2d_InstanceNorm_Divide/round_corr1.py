import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# round-half-up f32 -> tf32 (keep top 10 mantissa bits) — emulates cuDNN tf32.
# mask 0xFFFFE000 must be written as signed int32 literal -8192 (else overflow).
# ---------------------------------------------------------------------------
@triton.jit
def _to_tf32(x):
    xi = x.to(tl.int32, bitcast=True)
    xi = (xi + 0x1000) & -8192
    return xi.to(tl.float32, bitcast=True)


# ---------------------------------------------------------------------------
# Layout transform kernels (done in Triton to stay pure-Triton; no torch.permute)
# ---------------------------------------------------------------------------
@triton.jit
def transform_input_kernel(X, XT, IC, IH, IW, BLOCK_IC: tl.constexpr):
    # NCHW (N,IC,IH,IW) -> NHWC (N,IH,IW,IC). One program per (n,ih,iw).
    pid = tl.program_id(0)
    iw = pid % IW
    t = pid // IW
    ih = t % IH
    n = t // IH
    ic = tl.arange(0, BLOCK_IC)
    mask = ic < IC
    src = X + ((n * IC + ic) * IH + ih) * IW + iw          # x[n, ic, ih, iw]
    val = tl.load(src, mask=mask, other=0.0)
    dst = XT + ((n * IH + ih) * IW + iw) * IC + ic         # xt[n, ih, iw, ic]
    tl.store(dst, val, mask=mask)


@triton.jit
def transform_weight_kernel(W, WT, OC, IC, KH, KW, BLOCK_OC: tl.constexpr):
    # (OC,IC,KH,KW) -> (KH,KW,IC,OC). One program per (kh,kw,ic).
    pid = tl.program_id(0)
    ic = pid % IC
    t = pid // IC
    kw = t % KW
    kh = t // KW
    oc = tl.arange(0, BLOCK_OC)
    mask = oc < OC
    src = W + ((oc * IC + ic) * KH + kh) * KW + kw         # w[oc, ic, kh, kw]
    val = tl.load(src, mask=mask, other=0.0)
    dst = WT + ((kh * KW + kw) * IC + ic) * OC + oc        # wt[kh, kw, ic, oc]
    tl.store(dst, val, mask=mask)


# ---------------------------------------------------------------------------
# Implicit-GEMM conv2d. NHWC input, (KH,KW,IC,OC) weight, NCHW output.
# Operands rounded f32->tf32 (round-half-up) then ieee fp32 dot -> matches
# cuDNN tf32 reference. BLOCK_K == IC so each k-step is one (kh,kw) tap with
# the full contiguous IC contraction dim.
# ---------------------------------------------------------------------------
@triton.jit
def conv_kernel(
    XT, WT, BIAS, Y,
    N, IH, IW, OC, OH, OW, M,
    IC: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)           # flattened (n,oh,ow)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)           # output channel (oc)
    m_mask = rm < M
    n_mask = rn < OC

    # Clamp OOB lanes to a valid element so no OOB address is ever formed.
    rm_safe = tl.where(m_mask, rm, 0)
    rn_safe = tl.where(n_mask, rn, 0)

    ohw = OH * OW
    n_idx = rm_safe // ohw
    rem = rm_safe % ohw
    oh = rem // OW
    ow = rem % OW

    ic = tl.arange(0, IC)                                  # BLOCK_K = IC, contiguous
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for tap in tl.static_range(0, KH * KW):
        kh = tap // KW
        kw = tap % KW
        ih = oh + kh
        iw = ow + kw
        # A[m, ic] = xt[n, ih, iw, ic]  (ic contiguous, stride 1)
        a_ptr = XT + ((n_idx * IH + ih) * IW + iw)[:, None] * IC + ic[None, :]
        a = tl.load(a_ptr)
        # B[ic, oc] = wt[kh, kw, ic, oc]  (oc contiguous => standard-B layout)
        b_ptr = WT + (tap * IC + ic)[:, None] * OC + rn_safe[None, :]
        b = tl.load(b_ptr)
        # emulate cuDNN: round both operands to tf32, accumulate in fp32 (ieee)
        a = _to_tf32(a)
        b = _to_tf32(b)
        acc += tl.dot(a, b, input_precision="ieee")

    acc += tl.load(BIAS + rn_safe)[None, :]

    # store NCHW: y[n, oc, oh, ow]
    y_ptr = Y + n_idx[:, None] * (OC * ohw) + rn_safe[None, :] * ohw + rem[:, None]
    tl.store(y_ptr, acc, mask=m_mask[:, None] & n_mask[None, :])


# ---------------------------------------------------------------------------
# InstanceNorm2d (per-(n,c) over spatial, biased var) fused with /divide_by.
# One program per (n,c) over a contiguous OH*OW block; two static passes.
# ---------------------------------------------------------------------------
@triton.jit
def instnorm_div_kernel(
    Y, OUT, inv_div, eps,
    NUMEL: tl.constexpr, BLOCK: tl.constexpr, STEPS: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * NUMEL

    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for i in tl.static_range(0, STEPS):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < NUMEL
        x = tl.load(Y + base + off, mask=mask, other=0.0)
        s += tl.sum(x, axis=0)
        ss += tl.sum(x * x, axis=0)

    mean = s / NUMEL
    var = ss / NUMEL - mean * mean                          # biased variance
    scale = inv_div / tl.sqrt(var + eps)                    # fold 1/divide_by
    bias = -mean * scale

    for i in tl.static_range(0, STEPS):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < NUMEL
        x = tl.load(Y + base + off, mask=mask, other=0.0)
        tl.store(OUT + base + off, x * scale + bias, mask=mask)


# ---------------------------------------------------------------------------
# Conv param holder named 'conv' so state_dict keys are conv.weight/.bias.
# Manual init replicates nn.Conv2d.reset_parameters distribution & RNG order.
# ---------------------------------------------------------------------------
class _ConvParams(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        fan_in = in_channels * kernel_size * kernel_size
        bound = 1.0 / math.sqrt(fan_in)                     # kaiming_uniform_(a=sqrt(5))
        with torch.no_grad():
            w = torch.empty(out_channels, in_channels, kernel_size, kernel_size)
            w.uniform_(-bound, bound)                       # 1st RNG draw (weight)
            b = torch.empty(out_channels)
            b.uniform_(-bound, bound)                       # 2nd RNG draw (bias)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(b)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.divide_by = divide_by
        self.eps = 1e-5
        self.conv = _ConvParams(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        N, IC, IH, IW = x.shape
        OC = self.out_channels
        KH = KW = self.kernel_size
        OH = IH - KH + 1
        OW = IW - KW + 1
        M = N * OH * OW

        w = self.conv.weight.contiguous()
        b = self.conv.bias.contiguous()

        # --- layout transforms (Triton copy kernels) ---
        BLOCK_IC = triton.next_power_of_2(IC)
        xt = torch.empty((N, IH, IW, IC), device=x.device, dtype=torch.float32)
        transform_input_kernel[(N * IH * IW,)](x, xt, IC, IH, IW, BLOCK_IC=BLOCK_IC)

        BLOCK_OC = triton.next_power_of_2(OC)
        wt = torch.empty((KH, KW, IC, OC), device=x.device, dtype=torch.float32)
        transform_weight_kernel[(KH * KW * IC,)](w, wt, OC, IC, KH, KW, BLOCK_OC=BLOCK_OC)

        # --- implicit-GEMM conv (cuDNN-tf32-emulated) -> NCHW ---
        y = torch.empty((N, OC, OH, OW), device=x.device, dtype=torch.float32)
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(OC, BLOCK_N))
        conv_kernel[grid](
            xt, wt, b, y,
            N, IH, IW, OC, OH, OW, M,
            IC=IC, KH=KH, KW=KW,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=1,
        )

        # --- fused InstanceNorm + divide ---
        out = torch.empty_like(y)
        NUMEL = OH * OW
        BLOCK = 1024
        STEPS = triton.cdiv(NUMEL, BLOCK)
        instnorm_div_kernel[(N * OC,)](
            y, out, 1.0 / self.divide_by, self.eps,
            NUMEL=NUMEL, BLOCK=BLOCK, STEPS=STEPS,
            num_warps=4,
        )
        return out


batch_size = 128
in_channels = 64
out_channels = 128
height = width = 128
kernel_size = 3
divide_by = 2.0


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, divide_by]