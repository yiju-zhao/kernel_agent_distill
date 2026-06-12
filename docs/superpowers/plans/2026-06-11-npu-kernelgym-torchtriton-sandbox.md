# NPU KernelGym Torch+Triton Sandbox Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `sandbox/npu-kernelgym-torchtriton`, a permissive NPU KernelGym sandbox that accepts pure PyTorch, mixed PyTorch+Triton, and pure Triton implementations by default.

**Architecture:** Copy the existing `sandbox/npu-kernelgym` sandbox and change only the copy. The new sandbox defaults requests/tasks/workers to `backend="torch"` and default `run_triton_detection=False`, while preserving explicit opt-in Triton-only detection for debugging.

**Tech Stack:** Python, FastAPI/Pydantic, dataclasses, pytest, KernelGym toolkit/backends.

---

## File Structure

- Create `sandbox/npu-kernelgym-torchtriton/` by copying `sandbox/npu-kernelgym/`.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/common.py` to add `Backend.TORCH`.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/schema/task.py` to default all KernelBench task backend fields to `"torch"`.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/schema/simple_task.py` to default kernel_simple task backend to `"torch"`.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/server/api/models.py` to default `EvaluationRequest.backend` to `Backend.TORCH`.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/config/settings.py` to default `DEFAULT_BACKEND` to `"torch"`.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/toolkit/validation.py` to default early kernel validation to `"torch"`.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/workflow/kernelbench.py` so implicit Triton detection defaults to false.
- Modify `sandbox/npu-kernelgym-torchtriton/kernelgym/toolkit/kernelbench/toolkit.py` so direct toolkit execution uses the same default.
- Modify `sandbox/npu-kernelgym-torchtriton/npu_verify_worker.py` so relay requests default to `backend="torch"` and `run_triton_detection=False`.
- Modify `sandbox/npu-kernelgym-torchtriton/README.md` to document the permissive sandbox behavior.
- Add `sandbox/npu-kernelgym-torchtriton/kernelgym/tests/test_torchtriton_defaults.py`.
- Add one worker payload test to `sandbox/npu-kernelgym-torchtriton/npu_verify/tests/test_worker_process_one.py`.

### Task 1: Scaffold Copied Sandbox

**Files:**
- Create: `sandbox/npu-kernelgym-torchtriton/`

- [ ] **Step 1: Copy the existing sandbox**

Run:

```bash
cp -a sandbox/npu-kernelgym sandbox/npu-kernelgym-torchtriton
```

Expected: `sandbox/npu-kernelgym-torchtriton/README.md` exists and matches the original before behavior changes.

- [ ] **Step 2: Confirm original sandbox is untouched**

Run:

```bash
git diff -- sandbox/npu-kernelgym
```

Expected: no diff.

### Task 2: Add Failing Tests for Permissive Defaults

**Files:**
- Create: `sandbox/npu-kernelgym-torchtriton/kernelgym/tests/test_torchtriton_defaults.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/npu_verify/tests/test_worker_process_one.py`

- [ ] **Step 1: Write backend/default tests**

Create `sandbox/npu-kernelgym-torchtriton/kernelgym/tests/test_torchtriton_defaults.py`:

```python
import pytest


REF_CODE = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return torch.relu(x)
"""

KERNEL_CODE = """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        return torch.relu(x)
"""


def _install_torch_npu_stub(monkeypatch):
    import torch

    if hasattr(torch, "npu"):
        return

    class NpuStub:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def current_device():
            return 0

    monkeypatch.setattr(torch, "npu", NpuStub(), raising=False)


def test_backend_enum_and_api_request_default_to_torch():
    from kernelgym.common import Backend
    from kernelgym.server.api.models import EvaluationRequest

    assert Backend.TORCH.value == "torch"

    request = EvaluationRequest(
        task_id="task-defaults",
        reference_code=REF_CODE,
        kernel_code=KERNEL_CODE,
    )

    assert request.backend == Backend.TORCH


def test_task_dataclasses_default_to_torch():
    from kernelgym.schema.task import (
        EvaluationTask,
        KernelEvaluationTask,
        ReferenceTimingTask,
    )
    from kernelgym.schema.simple_task import KernelSimpleTask

    eval_task = EvaluationTask(
        task_id="task-eval",
        reference_code=REF_CODE,
        kernel_code=KERNEL_CODE,
    )
    ref_task = ReferenceTimingTask(
        task_id="task-ref",
        base_task_id="task-eval",
        reference_code=REF_CODE,
    )
    kernel_task = KernelEvaluationTask(
        task_id="task-kernel",
        base_task_id="task-eval",
        reference_code=REF_CODE,
        kernel_code=KERNEL_CODE,
    )
    simple_task = KernelSimpleTask(
        task_id="task-simple",
        kernel_code=KERNEL_CODE,
    )

    assert eval_task.backend == "torch"
    assert ref_task.backend == "torch"
    assert kernel_task.backend == "torch"
    assert simple_task.backend == "torch"


def test_toolkit_defaults_disable_triton_detection_for_torch(monkeypatch):
    _install_torch_npu_stub(monkeypatch)

    from kernelgym.schema.task import EvaluationTask
    from kernelgym.toolkit.kernelbench.toolkit import KernelBenchToolkit

    task = EvaluationTask(
        task_id="task-flags",
        reference_code=REF_CODE,
        kernel_code=KERNEL_CODE,
    )

    run_correctness, run_triton_detection, run_performance = (
        KernelBenchToolkit()._resolve_eval_flags(task)
    )

    assert run_correctness is True
    assert run_triton_detection is False
    assert run_performance is True


def test_toolkit_keeps_explicit_triton_detection_opt_in(monkeypatch):
    _install_torch_npu_stub(monkeypatch)

    from kernelgym.schema.task import EvaluationTask
    from kernelgym.toolkit.kernelbench.toolkit import KernelBenchToolkit

    task = EvaluationTask(
        task_id="task-flags-explicit",
        reference_code=REF_CODE,
        kernel_code=KERNEL_CODE,
        run_triton_detection=True,
    )

    assert KernelBenchToolkit()._resolve_eval_flags(task)[1] is True


def test_early_kernel_validation_default_allows_pure_torch():
    from kernelgym.toolkit.validation import early_kernel_validation

    valid, error, error_code = early_kernel_validation(KERNEL_CODE)

    assert valid is True
    assert error == ""
    assert error_code is None


@pytest.mark.asyncio
async def test_workflow_kernel_payload_defaults_disable_triton_detection():
    from kernelgym.workflow.kernelbench import KernelBenchWorkflowController

    class FakeScheduler:
        def __init__(self):
            self.submitted = []

        async def submit(self, task):
            self.submitted.append(task)
            return task.payload["task_id"]

        async def wait(self, task_id, timeout=None):
            return {
                "task_id": task_id,
                "base_task_id": "workflow-defaults",
                "compiled": False,
                "correctness": False,
                "decoy_kernel": False,
                "kernel_runtime": 0.0,
                "metadata": {},
                "status": "failed",
                "error_message": "synthetic failure",
            }

        async def get_status(self, task_id):
            return {}

        async def cancel(self, task_id):
            return False

    scheduler = FakeScheduler()

    await KernelBenchWorkflowController().handle_request(
        {
            "task_id": "workflow-defaults",
            "reference_code": REF_CODE,
            "kernel_code": KERNEL_CODE,
        },
        scheduler,
    )

    payload = scheduler.submitted[0].payload
    assert payload["backend"] == "torch"
    assert payload["run_triton_detection"] is False
    assert payload["enable_triton_detection"] is False
```

- [ ] **Step 2: Add worker payload test**

Append this test to `sandbox/npu-kernelgym-torchtriton/npu_verify/tests/test_worker_process_one.py`:

```python
def test_eval_on_sandbox_defaults_to_torch_backend_and_no_triton_detection(monkeypatch):
    import json

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"compiled": true, "correctness": true, "decoy_kernel": false}'

    def fake_urlopen(req, timeout):
        captured.update(json.loads(req.data.decode()))
        return FakeResponse()

    monkeypatch.setattr(w.urllib.request, "urlopen", fake_urlopen)

    w.eval_on_sandbox(
        {
            "task_id": "T-payload",
            "reference_code": "ref",
            "kernel_code": "kernel",
            "entry_point": "Model",
        }
    )

    assert captured["backend"] == "torch"
    assert captured["run_triton_detection"] is False
```

- [ ] **Step 3: Run tests and verify they fail for the expected reason**

Run:

```bash
env PYTHONPATH=sandbox/npu-kernelgym-torchtriton /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest \
  sandbox/npu-kernelgym-torchtriton/kernelgym/tests/test_torchtriton_defaults.py \
  sandbox/npu-kernelgym-torchtriton/npu_verify/tests/test_worker_process_one.py::test_eval_on_sandbox_defaults_to_torch_backend_and_no_triton_detection \
  -q
```

Expected: failures mention missing `Backend.TORCH`, default backend `"triton"`, or missing `run_triton_detection`.

### Task 3: Implement Permissive Torch Defaults

**Files:**
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/common.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/schema/task.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/schema/simple_task.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/server/api/models.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/config/settings.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/toolkit/validation.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/workflow/kernelbench.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/kernelgym/toolkit/kernelbench/toolkit.py`
- Modify: `sandbox/npu-kernelgym-torchtriton/npu_verify_worker.py`

- [ ] **Step 1: Add `torch` backend enum**

In `kernelgym/common.py`, make `Backend`:

```python
class Backend(str, Enum):
    """Supported backend types."""

    CUDA = "cuda"
    TRITON = "triton"
    TORCH = "torch"
```

- [ ] **Step 2: Change dataclass backend defaults**

In `kernelgym/schema/task.py`, set the `backend` default to `"torch"` in
`EvaluationTask`, `ReferenceTimingTask`, and `KernelEvaluationTask`.

In `kernelgym/schema/simple_task.py`, set the `backend` default to `"torch"` in
`KernelSimpleTask`.

- [ ] **Step 3: Change API request default**

In `kernelgym/server/api/models.py`, set:

```python
backend: Backend = Field(default=Backend.TORCH, description="Backend type")
```

Update the example request `"backend"` value to `"torch"`.

- [ ] **Step 4: Change settings default**

In `kernelgym/config/settings.py`, set:

```python
default_backend: str = Field(default="torch", env="DEFAULT_BACKEND")
```

- [ ] **Step 5: Change early validation default**

In `kernelgym/toolkit/validation.py`, set:

```python
def early_kernel_validation(
    kernel_code: str,
    backend: str = "torch",
    entry_point: str = "Model",
) -> Tuple[bool, str, Optional[ErrorCode]]:
```

- [ ] **Step 6: Change workflow implicit Triton detection default**

In `kernelgym/workflow/kernelbench.py`, replace:

```python
if run_triton_detection is None:
    run_triton_detection = eval_task.backend == "triton"
```

with:

```python
if run_triton_detection is None:
    run_triton_detection = False
```

- [ ] **Step 7: Change toolkit implicit Triton detection default**

In `kernelgym/toolkit/kernelbench/toolkit.py`, replace:

```python
if run_triton_detection is None:
    run_triton_detection = task.backend == "triton"
```

with:

```python
if run_triton_detection is None:
    run_triton_detection = False
```

- [ ] **Step 8: Change relay worker payload defaults**

In `npu_verify_worker.py`, build the request body with:

```python
"backend": task.get("backend", "torch"),
"run_triton_detection": task.get("run_triton_detection", False),
```

- [ ] **Step 9: Run tests and verify they pass**

Run:

```bash
env PYTHONPATH=sandbox/npu-kernelgym-torchtriton /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest \
  sandbox/npu-kernelgym-torchtriton/kernelgym/tests/test_torchtriton_defaults.py \
  sandbox/npu-kernelgym-torchtriton/npu_verify/tests/test_worker_process_one.py::test_eval_on_sandbox_defaults_to_torch_backend_and_no_triton_detection \
  -q
```

Expected: all selected tests pass.

### Task 4: Document the New Sandbox

**Files:**
- Modify: `sandbox/npu-kernelgym-torchtriton/README.md`

- [ ] **Step 1: Add a top-level note**

Add this near the top of the README after the title:

```markdown
> **Torch+Triton sandbox variant:** this copy defaults to `backend="torch"` and does
> not enforce Triton-only implementation checks. Pure PyTorch, mixed PyTorch+Triton,
> and pure Triton `ModelNew` submissions are accepted by default and judged by
> compile/load success, correctness, and runtime. Use `run_triton_detection=true`
> only when you explicitly want the original Triton-only decoy check.
```

- [ ] **Step 2: Verify docs changed only in the new sandbox**

Run:

```bash
git diff -- sandbox/npu-kernelgym/README.md sandbox/npu-kernelgym-torchtriton/README.md
```

Expected: only `sandbox/npu-kernelgym-torchtriton/README.md` has a README change.

### Task 5: Final Verification

**Files:**
- Verify all files from Tasks 1-4.

- [ ] **Step 1: Run focused tests**

Run:

```bash
env PYTHONPATH=sandbox/npu-kernelgym-torchtriton /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest \
  sandbox/npu-kernelgym-torchtriton/kernelgym/tests/test_torchtriton_defaults.py \
  sandbox/npu-kernelgym-torchtriton/npu_verify/tests/test_worker_process_one.py \
  -q
```

Expected: tests pass.

- [ ] **Step 2: Compile changed Python files**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m py_compile \
  sandbox/npu-kernelgym-torchtriton/kernelgym/common.py \
  sandbox/npu-kernelgym-torchtriton/kernelgym/schema/task.py \
  sandbox/npu-kernelgym-torchtriton/kernelgym/schema/simple_task.py \
  sandbox/npu-kernelgym-torchtriton/kernelgym/server/api/models.py \
  sandbox/npu-kernelgym-torchtriton/kernelgym/toolkit/validation.py \
  sandbox/npu-kernelgym-torchtriton/kernelgym/workflow/kernelbench.py \
  sandbox/npu-kernelgym-torchtriton/kernelgym/toolkit/kernelbench/toolkit.py \
  sandbox/npu-kernelgym-torchtriton/npu_verify_worker.py
```

Expected: exit code 0.

- [ ] **Step 3: Confirm original sandbox remains unchanged**

Run:

```bash
git diff -- sandbox/npu-kernelgym
```

Expected: no diff.

- [ ] **Step 4: Review final diff**

Run:

```bash
git diff --stat
git diff -- docs/superpowers/specs/2026-06-11-npu-kernelgym-torchtriton-sandbox-design.md \
  docs/superpowers/plans/2026-06-11-npu-kernelgym-torchtriton-sandbox.md \
  sandbox/npu-kernelgym-torchtriton
```

Expected: changes are limited to the new spec, new plan, and new sandbox copy.
