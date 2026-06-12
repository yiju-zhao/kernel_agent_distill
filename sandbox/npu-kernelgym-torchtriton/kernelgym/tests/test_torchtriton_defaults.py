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
