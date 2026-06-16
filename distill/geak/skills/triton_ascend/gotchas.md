# Ascend Triton Gotchas

Ascend Triton gotchas for NPU kernel generation.

- If you see `grid should be less than 65536`, split work across another `program_id` axis or increase work per program.
- If you see `ub overflow`, reduce `BLOCK_OC`, `BLOCK_OW`, `BLOCK_K`, or accumulator rank.
- Keep padding and tail loads masked; clamp addresses only when the lane is masked out.
- For Conv1d/2d/3d, calculate output shape exactly from stride, padding, dilation, and kernel size.
- For ModuleDict references, unroll the known modules and call Triton wrappers on their weights and biases.
- For Embedding, use a Triton gather kernel over integer ids.
