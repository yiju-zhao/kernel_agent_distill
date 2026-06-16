# Triton-Ascend Kernel Generation

Use these rules when writing `ModelNew` for Ascend NPU:

- Every compute operator must be implemented by `@triton.jit`.
- `torch` and `nn` are allowed only for parameter storage, tensor allocation, shape plumbing, and reading weights.
- Avoid launch grid dimensions above 65535.
- Reduce tile sizes if the compiler reports UB overflow.
- Use fp32 accumulators for convolutions and reductions.
- Always mask padding and tail lanes.
- Do not call `nn.Conv*`, `nn.Embedding`, `F.*`, torch compute functions, or tensor compute methods in `forward`.
