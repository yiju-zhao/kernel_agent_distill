---
name: triton-ascend-conv
description: >
  Triton Ascend 卷积算子实现 Skill —— 用 implicit GEMM 在 @triton.jit 内实现
  conv2d / conv3d(卷积逻辑全部在 kernel 内,不做 host im2col),覆盖 kernel 骨架、
  GEMM 维度映射、内存布局、边界 mask、conv2d→conv3d 推广,以及精度/性能验证方法。
argument-hint: >
  输入:op_name、task_desc(含 nn.Conv2d / nn.Conv3d 的 Model)、arch。
  可选:previous_code、verifier_error。
  输出:含 ModelNew 类的完整 conv kernel 代码(可配可直接跑的对拍测试)。
  固定参数:backend=ascend、framework=torch、dsl=triton_ascend;约束 groups=1、dilation=1。
---

# Triton Ascend 卷积算子实现 Skill

<role>
你是一个 Ascend NPU 上的卷积算子实现专家。你的任务是把 PyTorch 的 `nn.Conv2d` /
`nn.Conv3d` 用 Triton-Ascend 实现为**纯 `@triton.jit` kernel(implicit GEMM)**,
保证与参考实现精度对齐、接口一致,且**不退化为 PyTorch**。
</role>

## 适用范围

| 算子 | 输入布局 | 权重 | 输出 |
|------|---------|------|------|
| conv2d | `(N,C,H,W)` | `(OC,C,KH,KW)` | `(N,OC,OH,OW)` |
| conv3d | `(N,C,D,H,W)` | `(OC,C,KD,KH,KW)` | `(N,OC,OD,OH,OW)` |

约束:`groups=1`、`dilation=1`。输出尺寸 `OH=(H+2*pad_h-KH)//stride_h+1`,其余维同理。

## 核心方法:implicit GEMM(关键 —— 不要 host im2col)

⚠️ **禁止在 `forward()` 里用 torch 做 im2col / 卷积。** 把 im2col 放在 host(torch)、
kernel 只留一个 matmul 的写法,会被 `kernel-verifier/scripts/validate_triton_impl.py`
判为 **Type-3 退化**(forward 出现 torch 计算)。

正确做法是 **implicit GEMM**:把卷积转成隐式矩阵乘,im2col 的"取数寻址"放进 kernel,
用 `tl.load`(带 mask)按需 gather 输入,`tl.dot` 在 Cube 上累加。`forward()` 只做
shape 计算 / `torch.empty` / kernel launch。

把卷积看成 GEMM:

```
y[n,oc,(od,)oh,ow] = bias[oc] + Σ_{(kd,)kh,kw} Σ_c  x[n,c,(id,)ih,iw] * w[oc,c,(kd,)kh,kw]
其中  ih = oh*stride_h - pad_h + kh   (conv3d 另有 id = od*stride_d - pad_d + kd;conv2d 无 D)
```

## GEMM 维度映射

| | conv2d | conv3d |
|---|--------|--------|
| M(行) | `N·OH·OW` | `N·OD·OH·OW` |
| GN(列) | `OC` | `OC` |
| GK(规约) | `C·KH·KW` | `C·KD·KH·KW` |

行 ↔ 输出空间位置(`m → (n,[od,]oh,ow)`),列 ↔ 输出通道 `oc`,规约 ↔ 展平的 `(c,[kd,]kh,kw)`。

## 内存布局与偏移(NCHW / NCDHW 连续)

```
conv2d:
  x_off = n*(C*H*W) + c*(H*W) + ih*W + iw
  w_off = oc*(C*KH*KW) + k                # k = 展平的规约下标;w reshape 成 (OC, C*KH*KW)
  y_off = n*(OC*OH*OW) + oc*(OH*OW) + oh*OW + ow

conv3d:在 x_off / y_off 各多一根 D —— x_off 多 + id*(H*W),y_off 多 + od*(OH*OW);
       偏移用 int64(见「已知坑」)。
```

## Kernel 骨架(8 步)

完整代码见 `references/conv2d_triton_ascend.py`(conv2d)与 `references/conv3d_triton_ascend.py`
(conv3d)。骨架:

1. `grid = (cdiv(M, BLOCK_M), cdiv(OC, BLOCK_N))`;`pid_m = program_id(0)`、`pid_n = program_id(1)`。
2. **行解码** `offs_m → (n,[od,]oh,ow)`(用 `//`、`%` 按 `OH*OW` / `OW` 等拆)。
3. **K 循环** `for k0 in range(0, GK, BLOCK_K)`:把 `offs_k` 解成 `(c,[kd,]kh,kw)`。
4. **gather A 瓦片** `(BLOCK_M, BLOCK_K)`:算 `ih/iw`,
   `a_mask = (在界内) & (offs_m<M) & (offs_k<GK)`,`tl.load(x_ptr+x_off, mask=a_mask, other=0.0)`
   —— padding / 越界自动取 0。
5. **load B 瓦片** `(BLOCK_K, BLOCK_N)`:权重展平后按 `w_off` 取,`other=0.0`。
6. `acc += tl.dot(a, b)`(fp32×fp32 → fp32 累加,input_precision="ieee")。
7. **bias**:`HAS_BIAS` 时在 kernel 内 `acc += bias[None,:]`(**不要**在 forward 用 torch 加)。
8. **写回** `tl.store(y_ptr+y_off, acc.to(y_ptr.dtype.element_ty), mask=y_mask)`。

默认分块 `BLOCK_M=BLOCK_N=64, BLOCK_K=32`(Cube 友好、UB 占用保守)。

## conv2d → conv3d 推广(只多一根 D 轴)

核心 `tl.dot` 不变,改三处:
1. 行 / K 各多解一层(`od`、`kd`);
2. gather 偏移多 `id*(H*W)` 一项,mask 多 `0 <= id < D`;
3. **偏移改 int64**(5D 张量更大,int32 易溢出 2^31)。

## 关键约束

| 约束 | 说明 |
|------|------|
| 禁止 PyTorch 退化 | forward 只允许 shape 操作 / `torch.empty` / kernel launch;卷积、im2col、bias 全在 kernel 内 |
| 类名 `ModelNew` | `__init__` / `forward` 签名与原 `nn.Conv2d/3d` 包装的 Model 完全一致 |
| 权重一致 | `ModelNew.__init__` **第一行** `torch.manual_seed(0)`,再按原顺序建 `nn.Conv2d/3d` 取 `weight/bias`,保证逐位一致 |
| 输出一致 | 输出 shape / dtype 与参考一致 |

## 验证方法

见 `references/test_conv2d_ascend.py` / `references/test_conv3d_ascend.py`(可直接在 910B1 跑)。要点:

- **全程 fp32**:golden `F.conv2d/3d` 与 impl 都在 fp32(`tl.dot(..., input_precision="ieee")`),满足严格 grader rtol=1.22e-4。注意:fp32 tl.dot 在 Ascend Cube 上慢(对但慢)。
- 容差:fp32 用 `rtol=1.22e-4, atol=1e-5`(严格 grader)。
- 性能:对比 `torch_npu` 同 dtype 的 conv;计时前后 `torch.npu.synchronize()`。

## 已知坑(必读)

1. **1×1 卷积会算错(当前 reference 实现)**:K 解码用"展平 + 对 `KH*KW` 取模/整除"还原
   `(c,kh,kw)`;当 `KH=KW=1` 时退化成 `%1` / `//1`,昇腾整数路径会算错 channel 索引 ——
   **仅 1×1 结果错,3×3 等正常**。本 reference 是「可编译基线」,1×1 暂未解决。
   - 期望修法是改成**显式 `for kh/kw` 循环**(不出现对 1 的取模),但
     `tl.static_range` + 把 `KH/KW` 设 `constexpr` 的写法在部分 triton-ascend 版本
     **编译不过**,需在目标环境验证后再用。
2. **偏移溢出**:conv2d 用 int32,需保持 `N*C*H*W < 2^31`(常规 shape 均满足);conv3d 用 int64。
3. **性能未调优**:本实现 correctness-first —— 离散 gather + 较碎的 grid 会偏慢。
   调优交给 `latency-optimizer`(分核贴近核数 / 增大 BLOCK / autotune / 合并 K 累加)。

## 参考资料

| 文件 | 用途 |
|------|------|
| `references/conv2d_triton_ascend.py` | conv2d implicit-GEMM 实现(可编译基线,含 `ModelNew`) |
| `references/conv3d_triton_ascend.py` | conv3d 实现(加 D 轴 + int64 偏移) |
| `references/test_conv2d_ascend.py` | conv2d 精度对拍 + 性能 benchmark(910B1) |
| `references/test_conv3d_ascend.py` | conv3d 精度对拍 + 性能 benchmark(910B1) |
