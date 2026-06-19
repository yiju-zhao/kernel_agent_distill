# Ralph-Style Search And External Skill Ingest Design

## Context

The current GEAK pipeline can record teacher traces, expose a file-backed
KernelBook CLI, mine failed-to-fixed lessons, and export static student SFT
samples. The next bottleneck is teacher strength and search quality. A teacher
without high-quality Ascend Triton references may fail before producing useful
distillation traces.

The external `AscendOpGenAgent/skills/triton` bundle is useful as a teacher
reference set. It includes generation, verification, latency optimization,
task extraction, sketch design, and multi-case split guidance. These files
should help the teacher solve harder problems, but they should not be treated
as final training data by default. The final Codebook should contain distilled
lessons that are backed by our own verifier and score history.

## Goals

- Let teacher runs use external Triton Ascend skills as runtime references.
- Store external skills in KernelBook with source provenance and metadata.
- Record which external skill files/snippets influenced each teacher round.
- Build a Ralph-style search loop that restarts the teacher with clean context
  while carrying forward only selected static state.
- Keep Codebook lessons evidence-driven: promote only mined lessons that link
  to passing or improving trace outcomes.
- Preserve raw external source files for audit, while exporting concise static
  context to the first-stage student.

## Non-Goals

- Do not train a student model in this phase.
- Do not install external skills globally into Claude Code or Codex by default.
- Do not blindly copy all external skill text into every prompt.
- Do not automatically promote external skill rules into canonical Codebook
  lessons without local trace evidence.
- Do not implement full dynamic multi-agent workflow in this slice.

## Design Summary

The pipeline becomes:

```text
external skills repo
  -> KernelBook source ingest
  -> teacher context retrieval
  -> Ralph-style teacher loop
  -> TraceRecorder with external_skill_refs
  -> verifier / scoreboard
  -> lesson miner
  -> evidence-backed Codebook lessons
  -> static student export
```

The external skills are a teacher aid, not the final Codebook. The Codebook is
the stable knowledge product. It contains local lessons with evidence and
provenance, and can cite external source files when they contributed to the
trajectory.

## Components

### 1. External Skill Ingest

Add a KernelBook importer that copies a local external skill directory into:

```text
kernelbook/sources/ascendopgenagent_triton/
  versions/<source_commit>/
    raw/
      kernel-generator/...
      kernel-verifier/...
      latency-optimizer/...
      kernel-splitter/...
      kernel-designer/...
      op-task-extractor/...
    manifest.json
```

`manifest.json` records:

- `source_name`: `ascendopgenagent_triton`
- `source_url`
- `source_commit`
- `imported_at_unix`
- `license`: `Apache-2.0`
- `root`
- file count and sha256 digest per file

The importer also emits searchable KernelBook documents under:

```text
kernelbook/external_refs/ascendopgenagent_triton/<source_commit>/
  latency-optimizer/vector_core_partition.md
  kernel-generator/triton-ascend-matmul.md
  ...
```

Each searchable document has a sidecar `.json` metadata file. Metadata includes:

- `source_name`, `source_commit`, `source_path`
- `kind`: `skill`, `reference`, or `script`
- `role`: `generator`, `verifier`, `optimizer`, `splitter`, `designer`,
  or `task_extractor`
- `backend`: `ascend`
- `dsl`: `triton_ascend`
- `ops`: inferred operation tags such as `matmul`, `reduce`, `elementwise`,
  `attention`, `sort_select`, `interpolate`, `pooling`, or `conv`
- `failures`: inferred tags such as `static_decoy`, `compile_error`,
  `output_mismatch`, `ub_overflow`, `grid_limit`, or `slow_perf`
- `optimizations`: inferred tags such as `constexpr`, `tiling`, `split_case`,
  `scalar_to_vector`, `avoid_scalar_lowering`, `vector_core_partition`,
  `autotune`, `dimension_merge`, `load_order`, or `pass_merge`
- `status`: `external_reference`

### 2. Teacher Context Builder

Add a lightweight context builder that selects external references for a
teacher round. Inputs:

- problem name and reference code
- op signature
- failure category from the previous verdict, if any
- phase: `generate`, `repair`, `optimize`, or `split`
- arch, if known
- context budget

Outputs:

- text snippets to include in the next teacher prompt
- `external_skill_refs` for trace provenance
- KernelBook CLI-style queries that produced the snippets

Selection should be deterministic and metadata-first:

1. Match backend and DSL.
2. Match role to phase.
3. Match op and failure tags.
4. Prefer concise `SKILL.md` sections and targeted reference files.
5. Cap the number of snippets.

The builder should not include every external document. For example, an
`output_mismatch` repair round for a Conv2d problem should prioritize
`kernel-generator` constraints and relevant verifier/anti-decoy guidance,
not every latency optimization reference.

### 3. Trace Provenance

Extend trace context to include:

```json
{
  "external_skill_refs": [
    {
      "source_name": "ascendopgenagent_triton",
      "source_commit": "595ce700122e1fea46d5bdc0949578b130ba404f",
      "source_path": "skills/triton/kernel-verifier/SKILL.md",
      "kernelbook_path": "external_refs/...",
      "query": "role=verifier failure=static_decoy",
      "reason": "preflight/anti-decoy guidance for repair round"
    }
  ]
}
```

This gives later lesson mining a way to answer: which external reference helped,
and did the next round improve?

Raw teacher reasoning can still be stored in `raw_events_restricted` when the
backend provides it, but default exports should rely on action/observation
records, selected snippets, diffs, verdicts, and short summaries.

### 4. Ralph-Style Search Runner

Add a runner that repeatedly starts clean teacher sessions. Each iteration sees
only a compact static state:

- problem definition
- current best kernel and score
- last failure or performance bottleneck
- selected KernelBook/external snippets
- score ledger summary
- anti-hack evaluation policy

The runner writes every candidate through the existing evaluator and
TraceRecorder. It should not require the teacher to remember previous context
through hidden memory. This directly addresses memory contamination risks seen
in long-running agent experiments.

Initial implementation can be backend-agnostic:

- `ask_fn` is injectable.
- `eval_fn` is injectable.
- context construction and score updates are pure Python.
- CLI support can come after the core loop is tested.

### 5. Scoreboard And Anti-Hack Policy

The scoreboard stores per-candidate outcome:

- correctness and strict-pass status
- speedup and timing summary
- verifier/backend metadata
- candidate kernel sha
- whether it became the new best
- discard reason
- anti-hack flags

Anti-hack flags include:

- static decoy / forbidden PyTorch compute
- no Triton kernel or unused Triton kernel
- infra failure
- suspicious benchmark policy violation
- baseline leakage or library delegation when detectable

The first slice should represent these as structured fields even if every guard
is not fully implemented yet. This makes future evaluator hardening compatible
with old traces.

### 6. Codebook Promotion

External skill text enters teacher context immediately, but Codebook lessons are
created only from local evidence. A promoted lesson should include:

- claim
- scope: ops, failures, backend, arch
- evidence: before and after trace ids
- external source refs, if any
- confidence and status

Example:

```json
{
  "claim": "For Ascend reduce over a non-last axis, group cases by inner_size and consider split kernels.",
  "scope": {
    "ops": ["reduce"],
    "failures": ["slow_perf"],
    "backend": ["ascend"]
  },
  "evidence": {
    "positive_traces": [{"before": "...", "after": "..."}],
    "external_refs": ["ascendopgenagent_triton@595ce70/kernel-splitter/references/reduce-split.md"]
  },
  "status": "pending_ablation"
}
```

The lesson starts as `pending_ablation`. A later experiment gate can promote it
to `canonical`.

## Data Flow

1. Import external skills into KernelBook source storage and searchable refs.
2. For each teacher round, build static context from local KernelBook plus
   external refs.
3. Run teacher and evaluator.
4. Record trace round with selected external references.
5. Update scoreboard and best kernel.
6. Build the next clean-session prompt from static state.
7. Mine lessons from failed-to-fixed or slow-to-faster transitions.
8. Export static student examples from traces, excluding raw CoT.

## Error Handling

- Import rejects unsafe paths and path traversal.
- Import records file digests so later source changes are explicit.
- Context builder returns an empty snippet list when no match exists.
- Trace recording remains optional and should not change evaluator behavior.
- Ralph loop treats ask errors and infra failures as non-promotable outcomes.
- Non-positive context limits produce no snippets.

## Testing

Focused unit tests should cover:

- Importing a miniature external skill tree preserves raw files, manifest, and
  searchable docs with metadata.
- Unsafe source paths or unsafe versions are rejected.
- Retrieval can find imported docs by role/op/failure/optimization metadata.
- Context builder selects relevant refs and records provenance.
- TraceRecorder accepts context containing `external_skill_refs`.
- Scoreboard chooses best strict-pass candidates and records discard reasons.
- Ralph loop carries best state across clean iterations with injectable
  teacher/evaluator fakes.

Integration smoke tests should run without a live NPU by using fake `ask_fn` and
`eval_fn`.

## Rollout

Phase 1:

- Implement external skill ingest and context builder.
- Extend trace context tests.
- Add a minimal scoreboard.

Phase 2:

- Add Ralph-style loop with injectable backend functions.
- Add CLI entry point for local experiments.
- Add Codebook lesson provenance fields.

Phase 3:

- Run a small NPU conv pilot with imported external skill references.
- Compare against static RAG baseline.
- Mine pending lessons and review them manually before canonical promotion.
