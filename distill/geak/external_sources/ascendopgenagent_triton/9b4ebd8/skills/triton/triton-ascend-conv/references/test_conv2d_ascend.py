"""
在 Ascend 910B1 上验证并 benchmark Triton-Ascend conv2d(implicit GEMM)。

跑法:
    export ASCEND_RT_VISIBLE_DEVICES=0
    source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按你的 CANN 路径
    python test_conv2d_ascend.py

做两件事(每个 shape):
  1. 精度:以 fp32 conv 为 golden,对拍 Triton fp16 输出(同一份权重,纯测 kernel 数学)
  2. 性能:torch_npu 的 fp16 conv2d vs Triton implicit-GEMM 的平均时延 + 加速比
"""

import time
import math

import torch
import torch_npu                       # noqa: F401  (导入即注册 npu 后端)
import torch.nn.functional as F

from conv2d_triton_ascend import ModelNew

DEVICE = "npu:0"

# (NB, C, H, W, OC, kernel, stride, padding, bias) —— 几个有代表性的卷积配置
SHAPES = [
    # 常规 3x3,same padding(ResNet 主干典型)
    dict(NB=16, C=64,  H=56,  W=56,  OC=64,  k=3, s=1, p=1, bias=True),
    # 第一层风格:小通道、大空间
    dict(NB=16, C=3,   H=224, W=224, OC=64,  k=3, s=1, p=1, bias=True),
    # 1x1 pointwise
    dict(NB=8,  C=128, H=28,  W=28,  OC=128, k=1, s=1, p=0, bias=True),
    # 带 stride 的下采样
    dict(NB=8,  C=256, H=14,  W=14,  OC=256, k=3, s=2, p=1, bias=True),
    # 无 bias
    dict(NB=4,  C=32,  H=64,  W=64,  OC=48,  k=3, s=1, p=1, bias=False),
]

# fp16 容差:golden 用 fp32 算,impl 在 fp32 累加,差异应主要来自 fp16 输入/输出量化
RTOL, ATOL = 1e-2, 1e-2


def bench(fn, x, warmup=10, iters=50):
    for _ in range(warmup):
        fn(x)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x)
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3   # ms


def run_one(cfg):
    NB, C, H, W = cfg["NB"], cfg["C"], cfg["H"], cfg["W"]
    OC, k, s, p, bias = cfg["OC"], cfg["k"], cfg["s"], cfg["p"], cfg["bias"]

    model = ModelNew(C, OC, k, stride=s, padding=p, bias=bias).half().to(DEVICE)
    x = torch.randn(NB, C, H, W, dtype=torch.float16, device=DEVICE)

    w = model.weight
    b = model.bias

    # ---- 精度:fp32 golden(同一份权重)----
    with torch.no_grad():
        golden = F.conv2d(x.float(), w.float(),
                          b.float() if b is not None else None,
                          stride=s, padding=p)
        out = model(x)

    out_f = out.float()
    diff = (out_f - golden).abs()
    max_abs = diff.max().item()
    denom = golden.abs().clamp_min(ATOL)
    max_rel = (diff / denom).max().item()
    ok_shape = tuple(out.shape) == tuple(golden.shape)
    passed = ok_shape and torch.allclose(out_f, golden, rtol=RTOL, atol=ATOL)

    # ---- 性能:torch_npu fp16 conv vs Triton ----
    def torch_fn(inp):
        return F.conv2d(inp, w, b, stride=s, padding=p)

    t_torch = bench(torch_fn, x)
    t_tri = bench(model, x)
    speedup = t_torch / t_tri if t_tri > 0 else float("nan")

    return dict(passed=passed, shape_ok=ok_shape,
                max_abs=max_abs, max_rel=max_rel,
                out_shape=tuple(out.shape),
                t_torch=t_torch, t_tri=t_tri, speedup=speedup)


def main():
    if not torch.npu.is_available():
        raise SystemExit("未检测到 NPU,请确认已 source set_env.sh 且 torch_npu 安装正确。")
    torch.npu.set_device(DEVICE)
    print(f"device = {DEVICE} | {torch.npu.get_device_name(0)}\n")

    header = (f"{'shape (NCHW)':>20} {'k/s/p':>8} {'out':>18} "
              f"{'pass':>5} {'max_rel':>9} {'torch(ms)':>10} {'triton(ms)':>11} {'speedup':>8}")
    print(header)
    print("-" * len(header))

    all_pass = True
    for cfg in SHAPES:
        r = run_one(cfg)
        all_pass &= r["passed"]
        shp = f"{cfg['NB']}x{cfg['C']}x{cfg['H']}x{cfg['W']}"
        ksp = f"{cfg['k']}/{cfg['s']}/{cfg['p']}"
        flag = "OK" if r["passed"] else "FAIL"
        print(f"{shp:>20} {ksp:>8} {str(r['out_shape']):>18} "
              f"{flag:>5} {r['max_rel']:>9.2e} {r['t_torch']:>10.3f} "
              f"{r['t_tri']:>11.3f} {r['speedup']:>7.2f}x")
        if not r["passed"]:
            print(f"      └─ max_abs={r['max_abs']:.3e} shape_ok={r['shape_ok']}")

    print("\n结果:", "全部通过 ✅" if all_pass else "存在失败 ❌")
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
