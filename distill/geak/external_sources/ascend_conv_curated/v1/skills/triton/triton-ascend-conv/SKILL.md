# Ascend Triton conv — correctness-first rulebook (curated)

Target: Ascend910_9362, Triton 3.5.1, PyTorch/torch_npu. The grader compares your
`ModelNew` output to the torch reference in **true FP32** (`conv.allow_hf32=False`)
at **rtol=1.220703125e-4, atol=1e-5**, over randomized inputs. Strict-pass =
correct AND pure-Triton (no torch compute in `forward`).

Distilled from 100+ real Ascend eval rounds + a verified probe. Follow in order.

## The iron rules (each earned from a failure mode)

1. **Correctness first, speed second.** Write the simplest kernel that is obviously
   correct; only optimize after it passes 5/5. Ambitious tiled/fused kernels
   regressed correctness in practice — a correct-but-slow kernel beats a fast wrong one.

2. **FP32 accumulation, always.** `acc = tl.zeros(..., dtype=tl.float32)`. Never use
   HF32/TF32/fp16 tricks or `int32`-bitcast rounding — they miss the tight rtol AND
   can crash the Ascend bishengir compiler (507015 aicore exception).

3. **If you use `tl.dot`, pass `input_precision="ieee"`.** The default is TF32
   (~1e-3 error) and WILL fail the grader. IEEE forces true FP32. (It is correct but
   slow on the Cube unit — acceptable for correctness-first.)

4. **Get the implicit-GEMM index decode exactly right.** M=OC, N=batch·OH·OW,
   K=IC·R·S. Decode each N-lane → (batch, oh, ow); each K-lane → (c, r, s);
   `ih = oh*stride − pad + r`, `iw = ow*stride − pad + s`. See
   `references/conv2d_tldot_ascend_verified.py` — a template proven correct on Ascend
   (5/5). Copy its structure; do not re-derive from scratch.

5. **Padding = value-mask AND address-clamp.** `in_bounds = (ih>=0)&(ih<H)&(iw>=0)&(iw<W)`;
   load with `mask=in_bounds, other=0.0` AND compute addresses from
   `tl.where(in_bounds, idx, 0)`. Boundary bugs are the #1 silent correctness killer
   (a kernel that is "95% correct" is almost always missing the boundary ring).

6. **Keep tiles within the Unified Buffer budget** (see
   `../kernel-generator/references/hw-ascend910-9362.md`). Oversized tiles →
   `ub_overflow` / aicore timeout (507014). Start small (e.g. 32×64×32) and only grow
   after it passes.

7. **Pure Triton only.** No `torch.*` / `F.*` / tensor-method compute in `forward` —
   that is a decoy and is rejected. Hold weights in an `nn.Parameter` container whose
   param path matches the reference (e.g. `conv.weight`) so `load_state_dict` aligns.

8. **`tl.math.tanh` is absent in Triton 3.5.1** — implement activations manually
   (e.g. tanh via `(1−e^{−2|x|})/(1+e^{−2|x|})` with sign).

## Two proven kernel shapes — pick by K = IC·R·S

- **Small K (e.g. depth/1D convs, K ≲ 16):** `tl.dot` on the Cube unit *times out* for
  tiny K. Use a **per-tap rank-1 vector FMA** instead — loop taps, accumulate
  `acc += w_vec[:, None] * x_vec[None, :]` in fp32. Simple, correct, and the proven
  path for tiny K.

- **Medium/large K (real 2D convs):** use the **`tl.dot` implicit-GEMM template**
  (`references/conv2d_tldot_ascend_verified.py`) with `input_precision="ieee"`.

Both are correct-first and currently slow; speed tuning (bigger UB-fit tiles, k-loop
pipelining, tf32x3-style precision) is a *separate* step after a strict pass.
