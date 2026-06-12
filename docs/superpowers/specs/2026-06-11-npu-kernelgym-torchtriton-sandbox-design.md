# NPU KernelGym Torch+Triton Sandbox Design

**Date:** 2026-06-11  
**Status:** approved design, pre-implementation

## Goal

Create a new sandbox at `sandbox/npu-kernelgym-torchtriton` based on the existing
`sandbox/npu-kernelgym`, but remove the Triton-only compliance policy. The new sandbox
must accept pure PyTorch, mixed PyTorch+Triton, and pure Triton `ModelNew` implementations,
then judge them by compile/load success, correctness, runtime, and the existing process
isolation.

The existing `sandbox/npu-kernelgym` remains unchanged and continues to enforce the
Triton-only policy.

## Current Constraint

The existing sandbox defaults to `backend="triton"` in API models, dataclass schemas, and
the relay worker. For `backend=="triton"`, workflow/toolkit defaults enable Triton usage
detection. The pipeline then calls
`kernelgym.toolkit.kernelbench.validate_triton_impl.fillKernelExecResult()`, which marks
otherwise-correct implementations as `decoy_kernel=True` when they:

- do not define a `@triton.jit` kernel,
- define a Triton kernel but do not call it from `ModelNew.forward()`, or
- call a Triton kernel but also use PyTorch computation in `forward()`.

Those rules are correct for the original Triton-only sandbox but are the behavior this
new sandbox must remove.

## Chosen Approach

Copy the existing sandbox directory to `sandbox/npu-kernelgym-torchtriton` and change only
the copied sandbox. The new sandbox defaults to a permissive `torch` backend:

- `backend="torch"` is accepted by the API schema.
- Dataclass task defaults use `backend="torch"`.
- `npu_verify_worker.py` sends `backend="torch"` and `run_triton_detection=False` when
  the upstream task does not override them.
- The existing KernelBench backend dispatcher routes `torch` through the current
  PyTorch/CUDA-style backend path, which already supports normal Python module loading and
  can execute PyTorch code, Triton code imported by the module, or a mix of both.
- Workflow/toolkit defaults do not run Triton usage detection unless a request explicitly
  asks for it with `run_triton_detection=True` or `enable_triton_detection=True`.

This keeps the original sandbox available for Triton-only experiments while making the
new sandbox's default behavior match the requested policy.

## Behavior

Default request behavior in `sandbox/npu-kernelgym-torchtriton`:

```json
{
  "backend": "torch",
  "run_triton_detection": false
}
```

Expected outcomes:

- Pure PyTorch implementation: can compile/load and is not marked as a decoy solely for
  using PyTorch computation.
- Mixed PyTorch+Triton implementation: can compile/load and is not marked as a decoy
  solely for combining host-side PyTorch operations with Triton kernels.
- Pure Triton implementation: continues to work through the permissive backend as long as
  the submitted module imports and launches Triton correctly.
- Explicit Triton-only check: callers may still pass `backend="triton"` and
  `run_triton_detection=True` for comparison/debugging, but this is no longer the default.

## Files

Create:

- `sandbox/npu-kernelgym-torchtriton/` as a copy of `sandbox/npu-kernelgym/`.

Modify only under the new directory:

- `kernelgym/common.py`: add `Backend.TORCH = "torch"`.
- `kernelgym/schema/task.py`: change KernelBench task dataclass backend defaults to `"torch"`.
- `kernelgym/schema/simple_task.py`: change kernel_simple task backend default to `"torch"`.
- `kernelgym/server/api/models.py`: change `EvaluationRequest.backend` default to
  `Backend.TORCH` and update examples/descriptions where they imply CUDA-only behavior.
- `kernelgym/config/settings.py`: change `default_backend` to `"torch"`.
- `kernelgym/toolkit/validation.py`: change `early_kernel_validation()` default backend
  to `"torch"`.
- `kernelgym/workflow/kernelbench.py`: make default Triton detection false for
  permissive torch mode while preserving explicit request overrides.
- `kernelgym/toolkit/kernelbench/toolkit.py`: mirror the workflow flag default for
  direct worker/toolkit execution.
- `kernelgym/backend/kernelbench/dispatcher.py`: keep routing `"torch"` to the existing
  PyTorch/CUDA-style backend.
- `npu_verify_worker.py`: default relay-submitted tasks to `backend="torch"` and
  `run_triton_detection=False`.
- `README.md`: add a short note that this sandbox accepts PyTorch, mixed PyTorch+Triton,
  and Triton implementations by default.

Add focused tests under the new directory:

- API/backend enum default accepts `"torch"`.
- KernelBench and kernel_simple dataclass defaults use `backend="torch"`.
- Early kernel validation accepts pure PyTorch by default.
- Workflow/toolkit flag resolution defaults Triton detection off for `backend="torch"`.
- Relay worker payload defaults to `backend="torch"` and `run_triton_detection=False`.
- Dispatcher maps `"torch"` to the PyTorch/CUDA-style backend path.

## Testing

Local tests should avoid requiring a live NPU. They should validate request/schema
behavior, flag resolution, and worker payload construction with fakes.

Recommended verification:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest sandbox/npu-kernelgym-torchtriton/npu_verify/tests \
  sandbox/npu-kernelgym-torchtriton/kernelgym/toolkit/kernelbench/tests \
  -q
```

If the copied sandbox does not already have a suitable toolkit test package, add small
unit tests beside the code being exercised and run those exact tests.

NPU runtime smoke testing remains manual/on-box:

1. Start `sandbox/npu-kernelgym-torchtriton`.
2. Submit a pure PyTorch `ModelNew`.
3. Submit a mixed PyTorch+Triton `ModelNew`.
4. Submit a pure Triton `ModelNew`.
5. Confirm correct implementations are not marked as `decoy_kernel=True` merely because
   of their implementation style.

## Out of Scope

- Refactoring the original `sandbox/npu-kernelgym`.
- Changing GEAK prompts or model generation policy.
- Removing the old Triton-only validator from the copied sandbox; it remains available
  for explicit opt-in checks.
- Reworking process isolation, timing, profiling, or correctness comparison semantics.
