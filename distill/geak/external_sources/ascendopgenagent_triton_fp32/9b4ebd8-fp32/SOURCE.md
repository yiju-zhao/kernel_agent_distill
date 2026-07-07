# brucexi999 triton-ascend-conv — fp32 patch of 9b4ebd8

Patched fork of `ascendopgenagent_triton/9b4ebd8` (upstream
brucexi999/AscendOpGenAgent@add-triton-ascend-conv-skill). The original conv
references ran `tl.dot` in fp16 on the Cube (comment: "fp16×fp16 → fp32 累加")
and were tuned for the fp16 tolerance (rtol=1e-2) — which FAILS our strict fp32
grader (rtol=1.22e-4, ~4-8x too coarse, ~37% pass).

Changes (conv2d + conv3d references + SKILL.md):
- `tl.dot(a, b)` -> `tl.dot(a, b, input_precision="ieee")`  (true fp32 on Cube)
- skill get_inputs() fp16 -> fp32; output already inherits input dtype
- SKILL.md precision/tolerance guidance fp16 -> fp32

Result: correct under the strict fp32 grader, but SLOW (fp32 tl.dot on the Ascend
Cube is the slow path). For fast-and-correct, the tf32x3 route is still needed.
The 9b4ebd8 snapshot is left untouched for provenance.
