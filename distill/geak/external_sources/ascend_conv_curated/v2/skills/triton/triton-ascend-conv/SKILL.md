# Ascend Triton conv — correctness-first rulebook (curated v2)

Target: Ascend910_9362, Triton 3.5.1, PyTorch/torch_npu. The grader compares your
`ModelNew` output to the torch reference in **true FP32** (`conv.allow_hf32=False`)
at **rtol=1.220703125e-4, atol=1e-5**, over randomized inputs. Strict-pass =
correct AND pure-Triton (no torch compute in `forward`).

Distilled from 100+ real Ascend eval rounds + verified probes. Follow in order.

## THE DEFAULT: per-tap vector rank-1 FMA (use this first, for every conv)

On Ascend, the proven-correct path is a **per-tap rank-1 vector FMA**, NOT `tl.dot`.
Copy `references/conv_vector_fma_ascend_verified.py` (verified correct on Ascend, 5/5)
and adapt the epilogue. Its core:

```
acc = tl.zeros((BLOCK_OC, BLOCK_OW), dtype=tl.float32)   # honest fp32
for ic, kh, kw (static_range over the K = IC*KH*KW taps):
    ih = oh*stride - pad + kh;  iw = ow*stride - pad + kw
    ih_ok = 0<=ih<H;  iw_ok = 0<=iw<W
    x = load(x_ptr + addr(clamp(ih), clamp(iw)), mask=ih_ok & iw_ok & ow_mask, other=0)
    w = load(w_ptr + addr(oc, ic, kh, kw), mask=oc_mask, other=0)
    acc += w[:, None] * x[None, :]                        # rank-1 outer product
```

This gets padding right and passes at the tight FP32 tolerance. It is slow but
**correct** — and a correct-but-slow kernel is the goal here.

## The iron rules (each earned from a failure mode)

1. **Correctness first.** Write the simplest correct kernel; do not optimize until it
   passes 5/5. Ambitious/fused/tiled kernels repeatedly regressed correctness.
2. **FP32 accumulation, always.** Never HF32/TF32/fp16 or int32-bitcast tricks — they
   miss the tolerance AND can crash the compiler (507015).
3. **Padding = value-mask AND address-clamp.** `mask=in_bounds, other=0.0` AND compute
   addresses from `tl.where(in_bounds, idx, 0)`. Boundary bugs are the #1 silent
   killer — a kernel that is "~95% correct" is missing the boundary ring.
4. **Pure Triton only.** No `torch.*`/`F.*`/tensor-method compute in `forward`. Hold
   weights in an `nn.Parameter` container whose param path matches the reference
   (`conv.weight`/`conv.bias`) so `load_state_dict` aligns and the decoy-gate passes.
5. **Keep tiles within the UB budget** (see
   `../kernel-generator/references/hw-ascend910-9362.md`). Oversized tiles →
   `ub_overflow` / aicore timeout (507014). Start small; grow only after it passes.
6. **`tl.math.tanh` is absent in Triton 3.5.1** — implement activations manually
   (tanh via `(1−e^{−2|x|})/(1+e^{−2|x|})` with sign).

## Do NOT reach for `tl.dot` to get correct

`tl.dot`/implicit-GEMM conv is a **trap on Ascend** for now, for two independent reasons:
- IEEE-FP32 (required for the grader) is *slow* on the Cube unit — it times out (507014)
  on real conv sizes.
- The im2col index math is easy to get structurally wrong — attempts repeatedly land at
  ~37% correct.

A correct `tl.dot` conv *is possible* (see `references/conv2d_tldot_ascend_verified.py`,
proven on Ascend for a small shape) but it is a **speed research path only**: pursue it
*after* a vector kernel already passes, and ONLY by copying that verified template
verbatim — never re-derive the indexing. For passing correctness, always use the vector
FMA default above.
