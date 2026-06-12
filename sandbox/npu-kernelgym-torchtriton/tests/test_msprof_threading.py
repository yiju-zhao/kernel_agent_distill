"""Unit tests for `enable_msprof` threading through the KernelGym request path.

Verifies the field survives every hop from the HTTP request down to the task
object the eval pipeline reads:

    EvaluationRequest (HTTP model)
      -> EvaluationTask.from_dict / to_dict
        -> _create_paired_tasks -> KernelEvaluationTask
          -> to_dict (scheduler payload) -> from_dict (worker)

No NPU runtime needed: these are plain dataclasses + a pydantic model.

    python3 -m unittest tests.test_msprof_threading    # from the sandbox root
"""

import importlib.util
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kernelgym.schema.task import EvaluationTask, KernelEvaluationTask
from kernelgym.workflow.kernelbench_helpers import _create_paired_tasks


def _load_models_module():
    """Load server/api/models.py standalone (its package __init__ pulls uvicorn,
    which isn't needed for the model definitions)."""
    path = os.path.join(ROOT, "kernelgym", "server", "api", "models.py")
    spec = importlib.util.spec_from_file_location("kgym_models_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestRequestModel(unittest.TestCase):
    def test_request_model_has_enable_msprof_default_none(self):
        try:
            models = _load_models_module()
        except Exception as e:  # pragma: no cover
            self.skipTest(f"models.py not loadable in this env: {e}")
        fields = models.EvaluationRequest.model_fields
        self.assertIn("enable_msprof", fields)
        self.assertIsNone(fields["enable_msprof"].default)

    def test_response_model_serializes_only_msprof_summary(self):
        # Regression: EvaluationResponse must DECLARE msprof_summary (else the
        # response model with extra="ignore" silently drops the workflow's
        # top-level promotion, and the summary only survives inside `metadata`
        # — which the trainer's feedback drop_keys then strips, so the model
        # never sees the profile). Conversely, msprof_num_kernels/_overhead_sec/
        # _error must NOT be declared/serialized at top level — they're log-only
        # diagnostics and would be noise in the model-facing feedback.
        try:
            models = _load_models_module()
        except Exception as e:  # pragma: no cover
            self.skipTest(f"models.py not loadable in this env: {e}")
        # Mirror server.py: EvaluationResponse(status=..., **_strip_status(result)).
        # extra="ignore" => the noise kwargs below are dropped, not stored.
        resp = models.EvaluationResponse(
            status="completed", task_id="t1", compiled=True, correctness=True,
            metadata={"msprof_summary": "buried", "msprof_num_kernels": 1, "device": "npu:6"},
            msprof_summary="=== msprof op summary ===\n[1] add_kernel",
            msprof_num_kernels=1, msprof_overhead_sec=29.88, msprof_error=None,
        )
        dumped = resp.model_dump() if hasattr(resp, "model_dump") else resp.dict()
        # summary survives top-level (reaches the model)...
        self.assertTrue(dumped.get("msprof_summary", "").startswith("=== msprof"))
        # ...the diagnostics do NOT (would be feedback noise).
        for noise in ("msprof_num_kernels", "msprof_overhead_sec", "msprof_error"):
            self.assertNotIn(noise, dumped)


class TestSchemaRoundTrip(unittest.TestCase):
    def test_evaluation_task_round_trip(self):
        et = EvaluationTask.from_dict({
            "task_id": "t1", "reference_code": "r", "kernel_code": "k",
            "enable_msprof": True,
        })
        self.assertIs(et.enable_msprof, True)
        self.assertIs(et.to_dict()["enable_msprof"], True)

    def test_kernel_task_round_trip(self):
        kt = KernelEvaluationTask.from_dict({
            "task_id": "t1", "base_task_id": "t1",
            "reference_code": "r", "kernel_code": "k", "enable_msprof": False,
        })
        self.assertIs(kt.enable_msprof, False)
        self.assertIs(kt.to_dict()["enable_msprof"], False)

    def test_default_is_none_when_absent(self):
        # None => the pipeline gate falls back to KERNELGYM_ENABLE_MSPROF env var.
        et = EvaluationTask.from_dict({
            "task_id": "t", "reference_code": "r", "kernel_code": "k",
        })
        self.assertIsNone(et.enable_msprof)


class TestHelperForwarding(unittest.TestCase):
    def _make_eval_task(self, enable_msprof):
        return EvaluationTask.from_dict({
            "task_id": "t1", "reference_code": "r", "kernel_code": "k",
            "backend": "triton", "device": "npu:0",
            "enable_msprof": enable_msprof,
        })

    def test_paired_tasks_forward_enable_msprof_true(self):
        _ref, kernel_task = _create_paired_tasks(self._make_eval_task(True))
        self.assertIs(kernel_task.enable_msprof, True)

    def test_paired_tasks_forward_enable_msprof_none(self):
        _ref, kernel_task = _create_paired_tasks(self._make_eval_task(None))
        self.assertIsNone(kernel_task.enable_msprof)


if __name__ == "__main__":
    unittest.main()
