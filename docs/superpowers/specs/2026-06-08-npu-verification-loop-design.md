# NPU kernel generation → verification → feedback loop — design

**Date:** 2026-06-08 · **Status:** approved design, pre-implementation

## 1. Goal

Run the GB10 GPU GEAK loop's method on **Ascend NPU**: generate Triton kernels for the
139 "conv not pass" KernelBench problems, verify them on the China server's NPU sandbox,
and feed verdicts back so the model iterates. Reuse the existing GEAK loop + reflector;
the only new transport is the already-built cross-site HTTPS queue relay.

## 2. Constraints (these force the architecture)

- **Generation needs the Claude/Opus API** → works **only on GB10** (HK VPS & China are
  unsupported regions; China is a locked green zone).
- **NPU eval** exists **only on the China server** (`sandbox/npu-kernelgym/`, `:10907`).
- GB10 and China cannot reach each other directly; they rendezvous through the relay VPS
  over HTTPS (`cluster/queue-relay/`, queues `code_queue` / `result_queue`). Already built,
  tested, documented (`docs/distributed-inference-verification.md`).

⇒ **GB10 = generator + reflector (the existing GEAK loop). China = thin NPU-eval worker.
Relay carries code one way, verdicts the other.**

## 3. Approach (chosen)

**Drop-in remote eval.** Today `geak_loop` calls `eval_client.evaluate(ref, kernel,
task_id)` → local `:10908` → returns a verdict dict (`parse_response` shape). We add a
`RemoteEvalClient.evaluate(...)` with the **same signature and same return dict**,
implemented as *enqueue to `code_queue` → poll `result_queue` for the matching `task_id`*.
The China worker maps the NPU `EvaluationResult` back into that dict. Net effect:
**`geak_loop.py`, `reflector.py`, `run_set.py` run unchanged.**

(Rejected: decoupled batch orchestrator — more parallelism but reimplements the loop's
control flow; revisit only if per-problem round-trip latency becomes the bottleneck. The
relay already supports many in-flight `task_id`s, so `run_set` fan-out gives concurrency
without it.)

## 4. Components

| # | Location | New/Reuse | Responsibility |
|---|---|---|---|
| 1 | GB10 `distill/geak/remote_eval_client.py` | **new** | `evaluate(ref, kernel, task_id, ...)` → `Relay.enqueue("code_queue", {task_id, reference_code, kernel_code, entry_point, backend:"triton"})` → poll `dequeue("result_queue")`, re-queue non-matching `task_id`s, return the verdict dict (same keys as `eval_client.parse_response`). Wait-timeout → synthetic `{compiled:false, error_message:"eval timed out"}`. Uses `relay_client.Relay` (GB10: `RELAY_URL=https://47.76.103.20`, no proxy). |
| 2 | GB10 `distill/geak/geak_loop.py` (or `run_set.py`) | **reuse + switch** | env `EVAL_BACKEND=npu_remote` selects `RemoteEvalClient` instead of local `eval_client`. Default stays local GPU. |
| 3 | GB10 `distill/geak/npu_problem_loader.py` | **new (small)** | read the 139 `data/drkernel_python_conv_not_pass/*.py` as `reference_code`; `entry_point="Model"`; synthesize `prompt_text` from the reference via the existing conv template (`geak/templates/`), framed for **Triton-on-Ascend**. Emits the same problem dict `run_set` already consumes. |
| 4 | China `sandbox/npu-kernelgym/npu_verify_worker.py` | **new (~70 lines)** | loop: `Relay.dequeue("code_queue")` → POST `http://localhost:10907/evaluate` `{reference_code, kernel_code, entry_point, backend:"triton", num_correct_trials, num_perf_trials}` → **map `EvaluationResult` → verdict dict** → `Relay.enqueue("result_queue", {task_id, **verdict})`. Always enqueues a verdict (never drops a task). China: `RELAY_URL=https://47.76.103.20.nip.io` + proxy. |
| 5 | China `sandbox/npu-kernelgym/kernelgym/toolkit/kernelbench/correctness.py` | **patch (2 lines)** | capture the allclose diagnostic into metadata (see §7). |

## 5. Data flow

```
GB10  run_set(139 .py)                                   China  npu_verify_worker
  └ npu_problem_loader → prompt_text                       └ dequeue code_queue
  └ geak_loop: Opus(API) → Triton ModelNew                 └ POST :10907/evaluate (backend=triton)
  └ RemoteEvalClient.evaluate → enqueue code_queue ─────▶  └ map EvaluationResult → verdict
  ◀──────────── result_queue ◀── enqueue verdict ──────────┘
  └ reflector.build_feedback(verdict) → next ModelNew  (≤ N turns, until strict-pass or budget)
```

## 6. Verdict mapping (NPU `EvaluationResult` → `eval_client.parse_response` dict)

| reflector key | source |
|---|---|
| `compiled` | `compiled` |
| `correct` | `correctness` |
| `decoy_kernel` | `decoy_kernel` |
| `ast_compliant` | `not decoy_kernel` |
| `speedup` | `speedup` |
| `error_message` | **not compiled** → `metadata.compilation_error or error_message`; **compiled but wrong** → `metadata.correctness_detail` (rich allclose text from §7) `or metadata.correctness_issue or error_message`; **runtime error** → `metadata.runtime_error` |
| `diff` | `{"max_abs_err": float(metadata.max_difference[-1])}` when present, else `None` (locality lives in the `error_message` text) |
| `ast_violations` | `None` (NPU has no per-op list; `decoy_kernel` + `metadata` coverage stand in) |
| `raw` | full `EvaluationResult` |

The reflector null-checks every field, so it consumes this unchanged. On a correctness
fail the rich allclose text reaches the model via the `error_message` branch.

## 7. Sandbox patch — surface the correctness diagnostic

In `correctness.py`, both `except AssertionError as e:` blocks (in
`run_and_check_correctness` ~L412 and `run_and_check_correctness_fornpukernel` ~L532)
currently keep only `max_difference`/`avg_difference` + `correctness_issue="Output
mismatch"`, discarding the detailed message `e` produced by `_check_accuracy_allclose`
(which already prints `max_abs_err`, `pass_rate`, `failed_close_count`, and the first ~10
mismatch positions with golden/actual/abs_err).

**Patch:** in each block add
```python
metadata["correctness_detail"] = str(e)[:2000]
```
before returning. No behavior change, just preserves the diagnostic the model needs.
(The `_fornpukernel` variant also has a latent bug at its `max_diff` line — uses list
subtraction `output - output_new`; fix to per-tensor `fw_out - impl_out` while there if
that path is exercised.)

## 8. Error handling

- **Worker never drops a task:** NPU sandbox HTTP error / exception / timeout → enqueue a
  verdict with `compiled=false, error_message=<exc>` so the loop always gets a reply.
- **RemoteEvalClient wait-timeout** (e.g. 1200 s): return a synthetic timeout verdict; the
  loop treats it as a failed attempt and moves on, never hangs.
- **`task_id` matching:** worker echoes the exact `task_id`; RemoteEvalClient re-queues any
  non-matching item it pops (single verifier ⇒ rare). Generate unique `task_id` per
  (problem, attempt).
- **Idempotency / resumability:** `run_set` already skips done problems by transcript
  existence (keep that; remember CLAUDE.md gotcha — failed problems re-run).

## 9. Testing ladder

1. **Worker ↔ sandbox** (China, no relay): feed one known kernel to `npu_verify_worker`'s
   mapper against `:10907`; confirm verdict dict shape, incl. `correctness_detail` on a
   deliberately-wrong kernel.
2. **One round-trip** end-to-end: GB10 `RemoteEvalClient.evaluate` on 1 problem → worker →
   back; assert verdict reaches the loop.
3. **`run_set` on ~3 problems** with `EVAL_BACKEND=npu_remote`; eyeball reflector feedback
   quality (does the model get actionable correctness text?).
4. **Scale to 139.**

## 10. Out of scope / later

- NPU-specific reflector wording (Triton-Ascend tips) — v1 reuses the GPU reflector.
- Batch/parallel orchestrator — only if round-trip latency dominates.
- `n_mismatch`/`first_bad_index` as *structured* fields — text form (in `error_message`)
  is enough for v1.

## 11. File manifest

**New (GB10):** `distill/geak/remote_eval_client.py`, `distill/geak/npu_problem_loader.py`
**Edit (GB10):** `distill/geak/geak_loop.py` or `run_set.py` (EVAL_BACKEND switch)
**New (China):** `sandbox/npu-kernelgym/npu_verify_worker.py`
**Patch (China):** `sandbox/npu-kernelgym/kernelgym/toolkit/kernelbench/correctness.py`
**Reuse unchanged:** `geak/geak_loop.py` core, `geak/reflector.py`, `geak/run_set.py`,
`cluster/queue-relay/relay_client.py`, the relay VPS service.
