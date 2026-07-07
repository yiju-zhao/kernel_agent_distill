# AscendOpGenAgent Triton (Just-it) + conv graft

- Upstream: https://github.com/Just-it/AscendOpGenAgent/tree/main/skills/triton
- Commit: `595ce700122e1fea46d5bdc0949578b130ba404f`
- Local ingest root: `skills/triton`
- License: Apache-2.0, copied in `LICENSE`

The Just-it repo is a 6-stage Ascend Triton skill pipeline (op-task-extractor,
kernel-designer, kernel-generator, kernel-splitter, kernel-verifier,
latency-optimizer). It carries Ascend fundamentals, per-chip HW specs
(incl. `hw-ascend910-9362.md`, our target), a strict pure-Triton / no-torch
rule set, and design/tiling guidance — but it ships **no conv reference**.

`triton-ascend-conv/` is grafted in from
`brucexi999/AscendOpGenAgent@9b4ebd8` (`skills/triton/triton-ascend-conv`)
so conv problems still get the conv2d/conv3d references that the 2026-06-30
baseline run used, now combined with the Just-it Ascend knowledge.

Used by the native-skill Opus conv harness as the external KernelBook source.
