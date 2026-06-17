# 01_cover

This is an internal technical review of our latest NPU kernel-generation run. Claude Opus, acting as a teacher inside the GEAK loop, was asked to write pure-Triton convolution kernels for Ascend NPU and have them verified across sites on real hardware. Let me walk through what worked, what didn't, and the one genuinely interesting result.

---

# 02_tldr

Here is the headline first: three of ten problems came out correct, all in clean pure-Triton, and two of those were right on the very first try. The speedups look terrible, about one to three percent of the reference, but that is by design, because this was a correctness-only run with optimization switched off. The result worth remembering is the technique, not the speed: Opus discovered, on its own, that it had to emulate the NPU's reduced-precision arithmetic to match the reference.

---

# 03_context

To understand why, here is the setup. This is dynamic distillation, where Opus is the teacher generating kernels inside a feedback loop. The targets are 139 convolution references that our China NPU stack could not pass, and this run took the first ten. Kernels are generated here on the GB10, shipped to a real Ascend 910 verifier in China, and the verdict comes back over a relay. The question we are answering is simple: can Opus produce correct pure-Triton convolution on a completely different instruction set?

---

# 04_setup

The configuration matters for reading the numbers. Opus ran at extra-high effort inside the GEAK loop, with the goal set to correctness, three rounds maximum, and the optimization phase turned off. The pass gate requires two things at once: the result must be numerically correct, and the kernel must be pure Triton, with an abstract-syntax-tree check rejecting anything that leans on torch ops. Speed is measured, but it never affects pass or fail.

---

# 05_results

Here are all ten problems on one screen. Three passed, problems 1082, 1093, and 1360, and the other seven exhausted all three rounds without getting there. Notice the speedup column: every passing kernel sits far below one, which we will come back to. For now, the shape of the result is what matters. The simple fused convolutions passed, and the harder structural and higher-dimensional ones did not.

---

# 06_what_passed

Look closer at the three that passed, because they share a profile. 1082, a fused conv with divide and ReLU, and 1360, a one-dimensional conv, were both correct on the first attempt. 1093 needed one round of feedback and arrived through a clean two-kernel decomposition, even synthesizing its own tanh because this Triton build does not ship one. The common thread is single or double fused convolution, a simple epilogue, and small-to-medium tensors.

---

# 07_hf32_insight

This is the slide that matters. The Ascend Cube unit does its matmul in reduced precision, an eleven-bit mantissa called HF32, so an honest full-precision kernel is actually too accurate and fails the grader's tolerance. Opus worked this out and rounded every operand down to HF32 before the multiply-add, finding two equivalent ways to do it: a direct bit-manipulation, and a Veltkamp split with the constant four thousand ninety-seven. Nobody told it about HF32. It inferred the precision mismatch from failing checks and derived the fix across rounds. That is genuine cross-hardware reasoning.

---

# 08_what_failed

The failures cluster cleanly. One group is structural or dynamic Python: iterating a module dictionary, or mixing an embedding with a functional conv, things that are not really a convolution loop. The other group is simply heavier: three-dimensional convolution with an asymmetric kernel, a double conv over large tensors, a five-hundred-channel case. And one near-miss is worth flagging. Problem 173, a one-dimensional conv with ReLU, failed even though simpler relatives passed. It is sitting right at the capability boundary.

---

# 09_why_slow

Now, about those speedups. The passing kernels run roughly thirty to a hundred times slower than the reference, and that is entirely expected. With the goal set to correctness, there is no tiling, no vectorization, no memory coalescing, and the HF32 rounding adds overhead on every operand. This run only answers whether Opus can be correct, not whether it can be fast. For contrast, the same Opus and GEAK setup on GPU convolution, with optimization turned on, beat cuDNN by a factor of one and a third to one and a half. The headroom is real; we just did not exercise it here.

---

# 10_takeaways

So, two things work and three are limited. On the positive side, feasibility is demonstrated. Opus and GEAK produce correct, pure-Triton, gate-clean convolution on Ascend for the simple fused cases, and the cross-hardware numeric reasoning emerged without prompting. On the limits side, we are at a thirty-percent ceiling at three rounds, the structural and higher-dimensional ops are the wall, and there is no performance story yet, by design.

---

# 11_next_steps

That points to four next steps. First, optimize the generation prompt and its NPU guardrails. Second, improve the feedback sandbox, with richer error signals and faster, more robust cross-site evaluation. Third, distill the wins, like the HF32 trick and address clamping, into a reusable Ascend-Triton skill and templates the model can retrieve. And fourth, add a performance goal: turn the optimization phase on and chase speedup, not just correctness.

---

# 12_appendix

Everything here is reproducible. The results, the per-round transcripts, and the problem definitions are all on disk at the paths shown, the single command at the bottom re-runs the experiment, and the eval payloads are also recoverable from Redis. Thank you, and happy to dig into any specific kernel.
