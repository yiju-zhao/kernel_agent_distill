# NPU Pass Rate Pipeline Design

## Purpose

Improve the pass rate of the NPU remote GEAK loop by reducing avoidable failures before they reach the CN sandbox, giving Claude more relevant Triton-Ascend references, and turning sandbox verdicts into actionable feedback.

The immediate baseline is `npu_conv10_xhigh_correct_r3_netretry_20260615`: 3 strict passes out of 10 problems. The dominant failure modes were:

- Generated code still used forbidden compute paths such as `nn.Conv`, `nn.Embedding`, `ModuleDict` execution, or torch functional compute.
- Many candidates compiled and ran but failed output correctness.
- Several failures were runtime constraints specific to Ascend Triton, especially grid dimensions above 65535 and UB overflow from overly large tiles.
- A few rounds were infrastructure failures, such as relay disconnects or timeouts, and should not consume model repair rounds.

## Goals

- Increase strict pass rate on the same 10-problem NPU conv set.
- Reduce wasted CN sandbox calls for candidates that can be rejected statically.
- Make retry feedback specific enough for Claude to repair the actual failure mode.
- Build a reusable Triton-Ascend knowledge bundle that can be injected into Claude prompts.
- Preserve the current relay-based remote evaluation architecture.

## Non-Goals

- Do not replace the CN sandbox or relay protocol.
- Do not build a full automatic kernel search system yet.
- Do not optimize speed before correctness. For this phase, `goal=correct` remains the primary target.
- Do not import the entire `triton-lang/triton-ascend` repository into prompts. The injected context should be small and selected.

## Evidence From The Baseline

The 25 evaluated candidate rounds broke down as:

- 3 strict pass rounds.
- 12 output mismatch rounds.
- 5 remote timeout or disconnect rounds.
- 3 kernel runtime error rounds.
- 1 Triton compile/runtime error round.
- 1 CANN/TBE environment runtime error round.

The pass failures cluster into two groups:

- Candidate structure failures: generated code violates the pure-Triton rule and is rejected as `decoy_kernel=True`.
- Candidate math failures: generated code uses Triton but has wrong indexing, masking, padding, accumulation, activation, or precision behavior.

This means a prompt-only change is unlikely to be enough. The pipeline should provide:

- A pre-eval static gate.
- Better operation-specific templates.
- More structured feedback after evaluation.

## Proposed Architecture

Add a three-layer quality loop around the existing GEAK runner:

1. Static preflight gate before remote eval.
2. Reference-code-aware RAG retrieval.
3. Structured feedback classifier.

The existing flow is:

```text
problem prompt -> Claude -> extract code -> remote eval -> feedback -> Claude
```

The proposed flow is:

```text
problem reference_code
  -> op classifier
  -> prompt + selected templates + Triton-Ascend gotchas
  -> Claude
  -> extract code
  -> static gate
       -> if forbidden compute found: feedback without CN eval
       -> else: remote eval
  -> verdict classifier
  -> targeted feedback
  -> Claude
```

## Component Design

### 1. Prompt Hardening

Replace the current broad hard rule with a concrete checklist.

The system prompt should explicitly state:

- `forward()` must not call `nn.Conv*`, `nn.Linear`, `nn.Embedding`, `nn.ModuleDict` modules, `F.*`, or torch compute operators.
- `nn.Parameter`, tensor allocation, tensor shape inspection, `.contiguous()`, reshape/view/permutation for plumbing, and reading weights/bias are allowed only if they do not compute an operator result.
- Every compute operator in the reference must map to either a Triton kernel or a fused Triton epilogue.
- For Conv1d/2d/3d, handle stride, padding, dilation, bias, output shape, masks, and activation ordering exactly.
- For embedding, implement a Triton gather kernel instead of using `nn.Embedding`.
- For `ModuleDict`, unroll the known modules from `get_init_inputs()` and execute their weights through Triton kernels; do not call the modules.
- For Ascend Triton, avoid grid dimensions above 65535, reduce tile sizes on UB overflow, and prefer smaller tiles over compiler failure.

The prompt should include a self-audit block:

```text
Before returning code, verify:
1. No forbidden compute call remains.
2. Every reference operator appears in a Triton kernel or fused epilogue.
3. Every output shape matches the reference.
4. Every mask handles padding and bounds.
5. Grid dimensions are safe for Ascend.
```

### 2. Static Preflight Gate

Add a local static checker that runs before `eval_fn`.

Inputs:

- `reference_code`
- generated `kernel_code`
- problem name and round id

Outputs:

- `None` if the candidate is allowed to go to remote eval.
- A synthetic verdict if forbidden compute is detected.

The synthetic verdict should match the eval verdict shape:

```python
{
    "correct": False,
    "ast_compliant": False,
    "speedup": None,
    "compiled": None,
    "decoy_kernel": True,
    "error_message": "...",
    "diff": None,
    "ast_violations": [...],
}
```

The checker should use Python `ast` instead of string matching where possible. It should detect:

- Instantiating or calling `nn.Conv1d`, `nn.Conv2d`, `nn.Conv3d`, `nn.Linear`, `nn.Embedding`, `nn.ReLU`, `nn.Tanh`, pooling modules.
- Calling `F.*`.
- Calling torch compute functions such as `torch.relu`, `torch.abs`, `torch.clamp`, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.sum`, `torch.mean`, `torch.max`, `torch.softmax`, `torch.tanh`.
- Calling module objects from `ModuleDict` in `forward`.
- Tensor compute methods like `.sum()`, `.mean()`, `.max()`, `.softmax()`, `.relu()`, `.abs()`, `.clamp()`.
- Python loops over data dimensions inside `forward` that are not just iterating module metadata.

This gate prevents obvious decoys from consuming CN sandbox time and gives immediate feedback to the model.

### 3. Reference-Code-Aware RAG

The current retrieval uses `problem_name`, but the NPU problems are numeric names such as `1082` and `1203`. That prevents operation-specific templates from being selected.

Replace or supplement name-based retrieval with a classifier over `reference_code`.

The classifier should detect:

- `nn.Conv1d`, `nn.Conv2d`, `nn.Conv3d`
- `F.conv1d`
- `nn.Embedding`
- `ModuleDict`
- activations and elementwise ops: ReLU, Tanh, abs, clamp
- pooling ops
- reductions

The RAG output should include at most 2-4 selected references to avoid bloating prompts.

Initial template set:

- `conv1d.py`
- `conv2d.py`
- `conv3d.py`
- `embedding_gather.py`
- `module_dict_unroll.py`
- `elementwise_epilogue.py`
- `ascend_gotchas.md`

The local passed kernels from the baseline should be promoted into templates:

- `1082`: Conv2d + divide + ReLU.
- `1093`: Conv2d + AvgPool2d + Tanh.
- `1360`: Conv1d.

### 4. Triton-Ascend Knowledge Bundle

Create a local bundle derived from a small curated subset of the official Triton-Ascend repository and from locally verified kernels.

The official repository describes Triton-Ascend as a Triton compilation framework for Ascend NPUs. It should be treated as a source for constraints, examples, and gotchas, not as bulk prompt context.

Suggested location:

```text
distill/geak/skills/triton_ascend/
  SKILL.md
  gotchas.md
  templates/
    conv1d.py
    conv2d.py
    conv3d.py
    embedding_gather.py
    module_dict_unroll.py
    elementwise_epilogue.py
```

The bundle should emphasize patterns that survived this sandbox:

- Keep grid dimensions below the Ascend limit.
- Split large problem dimensions across multiple grid axes.
- Avoid large tiles that trigger UB overflow.
- Explicitly mask padding and tails.
- Use fp32 accumulators.
- Use explicit rounding patterns when matching framework convolution numerics requires it.
- Keep torch/nn usage limited to parameters, allocation, and shape plumbing.

### 5. Feedback Classifier

Replace the current generic `build_feedback(ev)` with a classifier that produces short targeted feedback.

Feedback categories:

- `static_decoy`: list exact forbidden constructs and tell the model to replace them with Triton kernels.
- `output_mismatch`: include pass rate, failed count, max/mean abs error, first bad positions, and likely root cause hints.
- `grid_limit`: tell the model to split grid axes or reduce per-axis launch count.
- `ub_overflow`: tell the model to reduce tile sizes and accumulator footprint.
- `cann_env_runtime`: mark as infrastructure noise and retry the same candidate instead of asking Claude to rewrite.
- `remote_timeout_or_disconnect`: mark as infrastructure noise and retry same candidate if safe.
- `compile_error`: show the first compiler error block and suggest the smallest syntax/type fix.
- `runtime_error`: show the failing line in generated code and the exception tail.

The feedback should include only the relevant template or gotcha for the observed failure. It should not repeat the entire initial prompt every round.

### 6. Infrastructure Retry Semantics

Remote failures that do not reflect candidate correctness should not consume a model round.

`RemoteEvalClient` or the GEAK loop should classify these as infrastructure errors:

- no `task_id`
- `Remote end closed connection`
- `remote eval timed out`
- relay/proxy HTTP errors

For these errors:

- Retry the same task id or same candidate up to a small limit.
- Do not append the failed synthetic verdict as feedback to Claude unless retries are exhausted.
- If retries are exhausted, record the round as infra-failed separately from model failure.

This matters for problem `154`, where all three rounds were effectively remote failures rather than meaningful kernel verdicts.

## Data Model Changes

Add round-level metadata to transcripts:

```python
{
    "phase": "correct",
    "round": 1,
    "eval": {...},
    "kernel_code": "...",
    "preflight": {
        "status": "passed" | "failed",
        "violations": [...],
    },
    "failure_category": "output_mismatch",
    "feedback_text": "...",
}
```

This makes analysis easier and avoids re-parsing raw error text.

## Testing Strategy

Unit tests:

- Static gate detects forbidden `nn.Conv`, `nn.Embedding`, `F.conv1d`, torch compute, and tensor compute methods.
- Static gate permits parameter allocation and shape plumbing.
- Reference-code classifier selects templates for Conv1d, Conv2d, Conv3d, Embedding, ModuleDict, and elementwise ops.
- Feedback classifier maps known baseline errors to the correct category.
- Infra retry logic does not consume a generation round for timeout or disconnect.

Integration tests:

- Run a fake eval loop where the first candidate is static-decoy and confirm no remote eval call is made.
- Run a fake eval loop where remote eval times out once and returns a verdict on retry, confirming only one generation round is consumed.
- Run a small problem set with local fake templates and confirm selected templates are injected into the initial prompt.

Operational validation:

- Re-run the same 10 NPU conv problems with `goal=correct`, `max_rounds=3`.
- Compare strict pass rate, decoy rate, output mismatch rate, and infra-failed round count against baseline.
- Optionally run `max_rounds=5` after the new feedback loop to measure whether better repair feedback scales.

## Rollout Plan

Phase 1:

- Add static gate and feedback classifier.
- Keep templates minimal.
- Re-run 10 problems and measure decoy reduction.

Phase 2:

- Add reference-code-aware RAG and local verified templates.
- Re-run 10 problems and measure pass rate improvement.

Phase 3:

- Curate Triton-Ascend gotchas and more templates.
- Add infra retry semantics.
- Re-run `154` separately to remove old worker/network contamination from the baseline.

## Risks

- Overly strict static gate could reject valid plumbing. Mitigation: start with clear forbidden compute calls and explicit allowlist tests.
- Prompt context may grow too large. Mitigation: inject at most a few selected templates.
- Templates may overfit the first 10 problems. Mitigation: keep operation templates generic and add tests on reference-code classification.
- Infra retries may duplicate remote results. Mitigation: task ids remain unique and stale result handling remains in `RemoteEvalClient`.

## Success Criteria

- Decoy rounds decrease materially on the same 10-problem set.
- Infrastructure failures are tracked separately and do not consume model repair rounds.
- Strict pass rate improves over 3/10 on `npu_conv10_xhigh_correct_r3_netretry_20260615` baseline.
- The transcript includes enough structured metadata to explain every failure without manual log scraping.
