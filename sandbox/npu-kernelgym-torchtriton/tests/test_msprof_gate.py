"""Unit tests for the msprof-op gate in the kernelbench eval pipeline.

Covers `_maybe_run_msprof_profile` gating + happy path + crash handling, and
that `eval_kernel_against_ref` exposes the `enable_msprof` parameter.

Runnable without the NPU runtime: `torch_npu` is stubbed if absent, and the
heavy `profile_and_summarize_source` is monkeypatched, so no real `msprof op`
subprocess is ever launched.

    python3 -m unittest tests.test_msprof_gate    # from the sandbox root
"""

import sys
import types
import unittest
from unittest import mock

import torch

# --- make the module importable off the NPU box -----------------------------
try:  # pragma: no cover - real NPU box has torch_npu
    import torch_npu  # noqa: F401
except Exception:  # pragma: no cover - CI / dev box without NPU
    sys.modules["torch_npu"] = types.ModuleType("torch_npu")
    if not hasattr(torch, "npu"):
        torch.npu = types.SimpleNamespace(is_available=lambda: False)

from kernelgym.toolkit.kernelbench import pipeline  # noqa: E402
from kernelgym.toolkit.kernelbench.pipeline import (  # noqa: E402
    _maybe_run_msprof_profile,
    eval_kernel_against_ref,
)

PROFILE_FN = "kernelgym.toolkit.kernelbench.msprof_profile.profile_and_summarize_source"

# A canned profiler result (what profile_and_summarize_source returns).
FAKE_RESULT = {
    "raw_metrics": {"0": {}},
    "summary_text": "=== msprof op summary ===\n[1] add_kernel (vector)",
    "msprof_wallclock_sec": 1.23,
    "num_kernels": 2,
}


class _FakeResult:
    """Stand-in for KernelExecResult (gate only touches .correctness/.metadata)."""

    def __init__(self, correctness=True, decoy_kernel=False):
        self.correctness = correctness
        self.decoy_kernel = decoy_kernel
        self.metadata = {}


def _run(enable_msprof, env_val, correctness=True, decoy_kernel=False,
         custom_src="KERNEL_SRC", device=0, profiler=None):
    """Invoke the gate with a mocked profiler; return (metadata, mock)."""
    res = _FakeResult(correctness=correctness, decoy_kernel=decoy_kernel)
    profiler = profiler or mock.Mock(return_value=FAKE_RESULT)
    with mock.patch.dict("os.environ", {"KERNELGYM_ENABLE_MSPROF": env_val}), \
            mock.patch(PROFILE_FN, profiler):
        _maybe_run_msprof_profile(
            kernel_exec_result=res,
            original_model_src="REF_SRC",
            custom_model_src=custom_src,
            entry_point="Model",
            device=device,
            verbose=False,
            enable_msprof=enable_msprof,
        )
    return res.metadata, profiler


class TestMsprofGate(unittest.TestCase):

    # ---- gating: each layer must independently stop the run -----------------

    def test_per_call_disable_skips(self):
        md, prof = _run(enable_msprof=False, env_val="1")
        self.assertEqual(md, {})
        prof.assert_not_called()

    def test_env_var_off_skips(self):
        md, prof = _run(enable_msprof=None, env_val="0")
        self.assertEqual(md, {})
        prof.assert_not_called()

    def test_incorrect_kernel_skips(self):
        md, prof = _run(enable_msprof=True, env_val="1", correctness=False)
        self.assertEqual(md, {})
        prof.assert_not_called()

    def test_decoy_kernel_skips(self):
        # A decoy can be numerically correct yet cheat (forbidden torch ops):
        # correctness=True but decoy_kernel=True must NOT be profiled.
        md, prof = _run(enable_msprof=True, env_val="1", correctness=True, decoy_kernel=True)
        self.assertEqual(md, {})
        prof.assert_not_called()

    def test_missing_source_skips(self):
        md, prof = _run(enable_msprof=True, env_val="1", custom_src=None)
        self.assertEqual(md, {})
        prof.assert_not_called()

    # ---- happy paths --------------------------------------------------------

    def test_explicit_true_stamps_only_summary_in_metadata(self):
        # metadata carries ONLY msprof_summary; num_kernels/overhead_sec/error
        # are log-only diagnostics and must NOT be stamped into metadata.
        md, prof = _run(enable_msprof=True, env_val="1")
        prof.assert_called_once()
        self.assertEqual(md["msprof_summary"], FAKE_RESULT["summary_text"])
        self.assertEqual(set(md), {"msprof_summary"})
        for noise in ("msprof_overhead_sec", "msprof_num_kernels", "msprof_error"):
            self.assertNotIn(noise, md)

    def test_none_with_env_on_runs(self):
        # enable_msprof=None falls through to the env-var gate.
        md, prof = _run(enable_msprof=None, env_val="1")
        prof.assert_called_once()
        self.assertIn("msprof_summary", md)

    def test_entry_point_gets_New_suffix(self):
        _, prof = _run(enable_msprof=True, env_val="1")
        self.assertEqual(prof.call_args.kwargs["entry_point"], "ModelNew")
        self.assertEqual(prof.call_args.kwargs["kernel_source"], "KERNEL_SRC")
        self.assertEqual(prof.call_args.kwargs["reference_source"], "REF_SRC")

    def test_device_index_resolution(self):
        # int device
        _, prof = _run(enable_msprof=True, env_val="1", device=2)
        self.assertEqual(prof.call_args.kwargs["device"], 2)
        # torch.device with an index
        _, prof = _run(enable_msprof=True, env_val="1", device=torch.device("cuda", 3))
        self.assertEqual(prof.call_args.kwargs["device"], 3)

    def test_empty_result_does_not_stamp_error_in_metadata(self):
        # msprof ran but captured nothing (exit!=0, not on PATH, no kernels):
        # the error is logged via the [MSPROF-GATE] line, NOT written to metadata.
        empty = mock.Mock(return_value={
            "raw_metrics": {}, "summary_text": "", "msprof_wallclock_sec": 0.08,
            "num_kernels": 0, "error": "binary not found on PATH: 'msprof' (cmd[0])",
        })
        md, prof = _run(enable_msprof=True, env_val="1", profiler=empty)
        prof.assert_called_once()
        self.assertEqual(md.get("msprof_summary"), "")   # empty summary still stamped
        self.assertNotIn("msprof_error", md)
        self.assertNotIn("msprof_num_kernels", md)

    # ---- robustness: profiler crash must not raise --------------------------

    def test_profiler_crash_is_caught(self):
        boom = mock.Mock(side_effect=RuntimeError("msprof blew up"))
        md, prof = _run(enable_msprof=True, env_val="1", profiler=boom)
        prof.assert_called_once()
        # crash is logged, not raised, and leaves metadata clean (no msprof keys)
        self.assertNotIn("msprof_error", md)
        self.assertNotIn("msprof_summary", md)

    # ---- wiring: eval_kernel_against_ref exposes the param ------------------

    def test_eval_signature_has_enable_msprof(self):
        import inspect
        sig = inspect.signature(eval_kernel_against_ref)
        self.assertIn("enable_msprof", sig.parameters)
        self.assertIsNone(sig.parameters["enable_msprof"].default)


if __name__ == "__main__":
    unittest.main()
