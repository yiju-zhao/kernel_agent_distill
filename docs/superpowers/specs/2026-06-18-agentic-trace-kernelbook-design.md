# Agentic Trace And KernelBook Pipeline Design

## Context

The current DrKernel lab already has the main pieces of a kernel-generation
teacher pipeline:

- A GEAK-style loop under `distill/geak/` that generates, evaluates, reflects,
  and repairs kernels.
- Local static preflight checks that reject obvious pure-Triton violations
  before consuming remote NPU verifier time.
- Triton-Ascend prompt knowledge under `distill/geak/skills/triton_ascend/`.
- Reference-code-aware template retrieval in `distill/geak/rag.py`.
- Remote NPU and local GPU KernelGYM evaluators that return correctness,
  decoy, speedup, and failure metadata.
- Existing result transcripts that include candidate kernels and verifier
  verdicts.
- A planned Codex trace backend that can persist raw generation events.

The next bottleneck is not only improving one prompt. The pipeline needs to
become a data-production system for future distillation: it should capture
agentic behavior, verifier observations, successful repairs, and automatically
evolve a small engineer-maintained codebook.

## Goals

- Build a trace format that captures the teacher agent's generate/evaluate/repair
  behavior as trainable action-observation data.
- Turn the current RAG bundle into a versioned, CLI-accessible `KernelBook`
  that agents can query with precise operations, failures, and examples.
- Automatically mine lessons from failed-to-fixed trajectories.
- Automatically create candidate skill/codebook versions and send them through
  an A/B experiment gate.
- Export first-stage student data as static context examples, without requiring
  the student to use tools yet.
- Preserve raw chain-of-thought or reasoning events when a backend exposes them,
  but isolate them from default training exports.

## Non-Goals

- Do not train the student model in this phase.
- Do not require a vector database for the first implementation.
- Do not replace the existing GEAK evaluator, preflight checker, queue relay, or
  verifier contract.
- Do not directly promote every mined lesson to the global system prompt.
- Do not put raw chain-of-thought into default SFT or RL datasets.

## Design Summary

The pipeline becomes:

```text
problem set
  -> teacher agent with CLI/codebook tools
  -> generate/evaluate/repair loop
  -> trace store
  -> lesson miner
  -> skill patch generator
  -> versioned KernelBook candidate
  -> A/B eval: baseline skill vs candidate skill
  -> promote / reject / scope-only
  -> static student dataset export
```

The central decision is to keep teacher runtime tool-rich while keeping the
first student dataset static:

- The teacher may use `rg`, file reads, `kernelbook` CLI, verifier calls, and
  profiling or trace lookup tools.
- The student first learns from distilled static context:
  `problem + selected snippets + previous feedback -> next kernel`.
- The same trace store keeps enough action-observation data to support later
  agentic training, where the student can learn tool calls.

## Architecture

### 1. TraceRecorder

`TraceRecorder` records runs, rounds, tool logs, generated kernels, verifier
outputs, and backend raw events.

Suggested layout:

```text
distill/traces/<run_id>/
  manifest.json
  rounds.jsonl
  artifacts/
    references/<sha256>.py
    prompts/<trace_id>.txt
    responses/<trace_id>.txt
    kernels/<sha256>.py
    diffs/<trace_id>.diff
    verdicts/<trace_id>.json
    tool_logs/<trace_id>.jsonl
    raw_events_restricted/<trace_id>.jsonl
```

`manifest.json` records global experiment conditions:

```json
{
  "run_id": "npu_conv10_skill_v4_ab",
  "created_at": "2026-06-18T00:00:00-04:00",
  "teacher_backend": "codex|claude|qwen",
  "skill_version": "triton_ascend@v4",
  "baseline_skill_version": "triton_ascend@v3",
  "problem_set": "problems_npu_conv10",
  "goal": "correct|fast",
  "max_rounds": 5,
  "sandbox": {
    "backend": "npu_remote",
    "verifier_version": null
  }
}
```

`verifier_version` is nullable because the current remote verifier may not
always expose a stable version id.

Each `rounds.jsonl` record is the smallest unit for training and lesson mining:

```json
{
  "trace_id": "abc123",
  "problem": {
    "name": "1093",
    "op_signature": ["conv2d", "avgpool2d", "tanh"],
    "reference_sha256": "...",
    "reference_code_ref": "artifacts/references/..."
  },
  "round": {
    "idx": 2,
    "phase": "correct",
    "goal": "fix_output_mismatch",
    "prev_kernel_sha256": "..."
  },
  "context": {
    "core_skill_version": "triton_ascend@v4",
    "static_snippets": ["gotchas:grid_limit", "template:conv2d"],
    "tool_queries": [
      {
        "tool": "kernelbook",
        "query": "examples --op conv2d --failure output_mismatch"
      },
      {
        "tool": "rg",
        "query": "tf32 round"
      }
    ],
    "files_read": ["kernelbook/gotchas/ascend_grid_limit.md"]
  },
  "candidate": {
    "kernel_sha256": "...",
    "kernel_ref": "artifacts/kernels/<sha>.py",
    "diff_from_prev_ref": "artifacts/diffs/<trace_id>.diff",
    "edit_summary": "Changed output index mapping and added padding mask."
  },
  "verdict": {
    "correct": false,
    "ast_compliant": true,
    "decoy_kernel": false,
    "failure_category": "output_mismatch",
    "speedup": null,
    "diff": {
      "max_abs_err": 0.12,
      "first_bad_index": [0, 3, 7, 2]
    }
  },
  "decision_summary": {
    "hypothesis": "Mismatch likely from padding/stride mapping.",
    "actual_fix": "Use oh + pad - kh before stride divisibility check.",
    "outcome": "strict_pass_in_next_round"
  },
  "raw_event_ref": {
    "stored": true,
    "path": "artifacts/raw_events_restricted/abc123.jsonl",
    "contains_cot": true,
    "training_export_allowed": false
  }
}
```

The trace uses action/observation summaries as the primary training surface:
tool calls, files read, code diffs, verifier results, and short repair
summaries. Raw chain-of-thought is stored only in the restricted archive when
available.

### 2. KernelBook

The current `distill/geak/skills/triton_ascend/` should evolve into a
versioned file-backed knowledge base.

Suggested layout:

```text
distill/geak/kernelbook/
  skills/
    triton_ascend/
      versions/
        v3/
        v4/
      current -> versions/v4
  lessons/
    canonical/
    rejected/
    pending_ablation/
  gotchas/
    ascend_grid_limit.md
    ub_overflow.md
    output_mismatch_indexing.md
  templates/
    conv1d.py
    conv2d.py
    conv3d.py
    convtranspose2d.py
    convtranspose3d.py
    reduction.py
    epilogue.py
  examples/
    passing/
      1093.json
      1093_best.py
  traces/
    index.jsonl
```

KernelBook is the first implementation of RAG. It should be precise,
auditable, and CLI-accessible rather than a prompt-only vector retrieval system.
Kernel generation queries are usually symbolic and failure-specific, so
metadata filtering plus `rg`/BM25-style search is a better first fit than a
vector database.

### 3. `kernelbook` CLI

The teacher agent should be able to query KernelBook like a human engineer
searching a codebase.

First commands:

```bash
kernelbook search --query "grid dimension 65535"
kernelbook retrieve --op conv2d --failure output_mismatch --backend ascend --limit 3
kernelbook examples --op convtranspose2d --strict-pass --limit 2
kernelbook trace --problem 1093 --show-fixes
kernelbook skill show --version current
kernelbook skill diff v3 v4
```

Retrieval order:

1. Filter by structured metadata: operation, backend, failure category, status,
   and skill version.
2. Search matched documents and examples with `rg` or a local BM25 index.
3. Rank by evidence quality: strict-pass examples, speedup, repeated support
   across problems, recency, and scope match.

The GEAK scaffold may still call retrieval automatically to build static
student context. The difference is that retrieval artifacts are now backed by
versioned files and traceable provenance.

### 4. LessonMiner

`LessonMiner` consumes trace batches and extracts candidate lessons from
failure-to-fix transitions:

```text
round_i verdict: output_mismatch / static_decoy / grid_limit / ub_overflow / compile_error
round_i kernel
round_i+1 kernel
round_i+1 verdict: strict_pass or improved
diff(kernel_i, kernel_i+1)
tool/files used between i and i+1
```

It produces scoped lessons:

```yaml
id: convtranspose2d_stride_padding_index_fix
claim: >
  For ConvTranspose2d, compute input coordinates by inverting the output
  index with padding and kernel offset before checking stride divisibility.
scope:
  ops: [convtranspose2d]
  backend: [gpu, ascend]
  failures: [output_mismatch]
evidence:
  positive_traces:
    - problem: 10_ConvTranspose2d_MaxPool_Hardtanh_Mean_Tanh
      before: corr1
      after: corr2
      before_failure: output_mismatch
      after_outcome: strict_pass
  negative_traces: []
patch_targets:
  - gotchas/output_mismatch_indexing.md
  - templates/convtranspose2d.py
confidence: candidate
```

First miner types:

- Failure-pattern lessons: grid limit, UB overflow, static decoy, output
  mismatch, compile/runtime errors.
- Diff-pattern lessons: index math changes, mask changes, tile size reductions,
  accumulator dtype changes, TF32 rounding changes.
- Example lessons: strict-pass kernels with metadata and summaries.

The miner must not over-generalize. A lesson from one ConvTranspose2d repair
should be scoped to ConvTranspose2d until A/B evidence supports broader use.

### 5. SkillMutator

`SkillMutator` applies mined lessons by creating a candidate KernelBook version:

```text
triton_ascend@v4
  -> triton_ascend@v5_candidate_<run_id>
```

It may edit:

- `SKILL.md`: high-confidence global rules only.
- `gotchas/*.md`: scoped failure modes and repair checklists.
- `templates/*.py`: reusable kernel skeletons.
- `examples/passing/*.json` and `.py`: verified example kernels.
- `anti_patterns/*.md`: known bad patterns.

Each mutation writes:

```text
mutation.patch
mutation_manifest.json
skill_diff.md
```

Example manifest:

```json
{
  "base_version": "v4",
  "candidate_version": "v5_candidate_20260618",
  "source_lessons": ["convtranspose2d_stride_padding_index_fix"],
  "changed_files": [
    "gotchas/output_mismatch_indexing.md",
    "templates/convtranspose2d.py"
  ],
  "risk_level": "medium",
  "requires_ablation": true
}
```

Candidate versions do not overwrite `current`. They must pass
`ExperimentGate` before promotion.

### 6. ExperimentGate

`ExperimentGate` runs an A/B comparison between the current baseline skill and
the candidate skill:

```text
skill vN baseline
skill vN+1 candidate
same problem set
same backend/model/round budget
same verifier
-> compare metrics
-> promote / reject / scope-only
```

Promotion policy:

- Promote when strict-pass count improves, no previously passing canary problem
  regresses, decoy rate does not worsen, and infrastructure failures are not
  meaningfully worse.
- Reject when strict-pass drops, a known canary fails, a new static-decoy
  pattern appears, prompt bloat causes timeout spikes, or the candidate hurts
  the target problem family.
- Scope-only when a lesson helps one operation family but hurts another. In
  that case, it should remain a scoped retrieval item instead of entering the
  global `SKILL.md`.

Example decision:

```json
{
  "baseline": "triton_ascend@v4",
  "candidate": "triton_ascend@v5_candidate",
  "problem_set": "npu_conv10",
  "decision": "promote|reject|scope_only",
  "metrics": {
    "strict_pass": {"baseline": 3, "candidate": 5},
    "decoy_rounds": {"baseline": 4, "candidate": 2},
    "avg_rounds_to_pass": {"baseline": 3.3, "candidate": 2.4},
    "speedup_geomean": {"baseline": 0.92, "candidate": 1.04}
  },
  "regressions": [],
  "promoted_files": ["gotchas/convtranspose2d.md"]
}
```

### 7. StudentExporter

`StudentExporter` turns rich traces into static datasets for the first student
phase.

It should generate three views:

1. Initial generation:

   ```text
   input: problem + compact skill + selected templates
   output: first candidate kernel
   ```

2. Repair generation:

   ```text
   input: problem + previous kernel + verifier feedback + selected gotchas
   output: repaired kernel
   ```

3. Optimization generation:

   ```text
   input: strict-pass kernel + profiling/speed feedback + optimization snippets
   output: faster strict-pass kernel
   ```

Filtering:

- Prefer strict-pass outputs and strict-pass-enabling repair steps.
- Exclude infrastructure failures from model-failure lessons.
- Keep decoy repairs when the output demonstrates a move from forbidden compute
  or structural gate failure to pure Triton.
- Do not use failed kernels as assistant outputs for SFT unless producing a
  preference/RL dataset.
- Exclude raw chain-of-thought by default.

Each exported sample keeps lineage:

```json
{
  "sample_id": "...",
  "source_trace_id": "...",
  "skill_version": "triton_ascend@v5",
  "view": "repair_sft",
  "input_context_refs": [
    "gotchas/convtranspose2d.md",
    "template/convtranspose2d.py"
  ],
  "output_kernel_sha256": "...",
  "label_quality": {
    "strict_pass_after_output": true,
    "speedup": 1.31,
    "raw_cot_excluded": true
  }
}
```

## Raw Chain-Of-Thought Policy

When a backend exposes raw reasoning or chain-of-thought events, the trace
backend may store them under:

```text
artifacts/raw_events_restricted/<trace_id>.jsonl
```

Default behavior:

- Store raw events when available for future research and debugging.
- Mark each trace with `contains_cot` and `training_export_allowed: false`.
- Keep raw events out of `rounds.jsonl` except for restricted references.
- Keep raw events out of all default student exporters.
- Require an explicit export flag, such as `--include-raw-cot`, for any future
  experiment that intentionally consumes them.
- Allow lesson mining to inspect raw events only as auxiliary evidence; emitted
  lessons must be cleaned summaries with provenance.

This preserves optional future value without allowing raw reasoning to silently
pollute first-stage static student training.

## Metrics

Primary metrics:

- Strict-pass count.
- Previously passing canary regressions.
- Decoy/static-preflight failure rate.
- Rounds to first strict pass.

Secondary metrics:

- Speedup/geomean speedup among strict-pass kernels.
- Prompt/context token size.
- Ask-error rate and generation latency.
- Remote evaluator infrastructure failure rate.
- Lesson promotion/rejection rate.

## Failure Handling

- Infrastructure failures are tagged separately and do not create model repair
  lessons unless repeated evidence shows the candidate triggers them.
- Candidate skill versions are immutable once evaluated.
- Promotion writes a decision artifact that names the source traces, mutation
  patch, A/B metrics, regressions, and promoted files.
- Rejected lessons are kept under `lessons/rejected/` with the reason so future
  miners do not rediscover them blindly.
- Scope-only lessons remain retrievable for matching operations but do not
  enter global prompt context.

## Rollout Plan

1. Define trace schemas and a small `TraceRecorder` writer around the existing
   GEAK loop.
2. Create the initial KernelBook directory and migrate current
   `triton_ascend` skill, gotchas, templates, and known passing kernels.
3. Implement `kernelbook search`, `retrieve`, `examples`, `trace`, and
   `skill diff` using metadata plus `rg`.
4. Add trace recording for prompt, response, kernel, verdict, preflight result,
   selected snippets, and optional raw backend events.
5. Implement a first `LessonMiner` for strict-pass examples and simple
   failure-to-fix transitions.
6. Implement `SkillMutator` to create candidate versions and mutation manifests.
7. Implement `ExperimentGate` report generation for baseline-vs-candidate runs.
8. Implement `StudentExporter` for static initial, repair, and optimization SFT
   views.

## Deferred Decisions And Defaults

- Store reference code as artifacts by default and put only hashes and artifact
  paths in `rounds.jsonl`. This avoids large JSONL records and keeps dataset
  exports explicit.
- Use the existing NPU conv-10 set as the first A/B gate. Add a mixed conv/GEMM
  canary only after the first end-to-end candidate promotion path works.
- Keep KernelBook search as metadata filtering plus `rg` for the first version.
  Add a local BM25 index only when the document count or query latency justifies
  it.
- Retain restricted raw-event archives by default. A cleanup policy should be a
  separate operational decision because premature deletion would destroy
  potentially valuable future distillation data.
