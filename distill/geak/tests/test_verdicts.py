import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.verdicts import classify_verdict, extract_error_details, is_infra_failure


def test_classifies_static_decoy():
    ev = {"decoy_kernel": True, "ast_violations": ["line 7: self.conv(x)"], "correct": False}
    assert classify_verdict(ev) == "static_decoy"


def test_classifies_static_decoy_from_canonical_flags_without_details():
    assert classify_verdict({"correct": True, "decoy_kernel": True, "ast_violations": None}) == "static_decoy"
    assert classify_verdict({"correct": False, "ast_compliant": False}) == "static_decoy"


def test_classifies_pass_without_ast_compliant_key():
    ev = {"compiled": True, "correct": True, "decoy_kernel": False}
    assert classify_verdict(ev) == "pass"


def test_classifies_output_mismatch_and_extracts_pass_rate():
    ev = {
        "compiled": True,
        "correct": False,
        "decoy_kernel": False,
        "error_message": "Validation failed: output mismatch:\n  pass_rate=53.072166%\n  failed_close_count=492074/1048576\n  max_abs_err=3.4e-04",
    }
    assert classify_verdict(ev) == "output_mismatch"
    details = extract_error_details(ev)
    assert details["pass_rate"] == 53.072166
    assert details["failed_close_count"] == "492074/1048576"


def test_classifies_diff_only_correctness_failure_as_output_mismatch():
    ev = {"compiled": True, "correct": False, "decoy_kernel": False,
          "diff": {"max_abs_err": 0.0312, "n_mismatch": 41}}
    assert classify_verdict(ev) == "output_mismatch"


def test_classifies_grid_limit_and_ub_overflow():
    assert classify_verdict({"error_message": "RuntimeError: grid should be less than 65536!"}) == "grid_limit"
    assert classify_verdict({"error_message": "error: ub overflow, requires 2228224 bits"}) == "ub_overflow"


def test_classifies_infra_errors():
    assert classify_verdict({"compiled": None, "error_message": "remote eval timed out after 1800s"}) == "remote_timeout_or_disconnect"
    assert classify_verdict({"compiled": None, "error_message": "Remote end closed connection without response"}) == "remote_timeout_or_disconnect"


def test_classifies_remote_infra_variants():
    assert classify_verdict({"compiled": None, "error_message": "remote timeout after 600s"}) == "remote_timeout_or_disconnect"
    assert classify_verdict({"compiled": None, "error_message": "remote closed connection"}) == "remote_timeout_or_disconnect"
    assert classify_verdict({"compiled": None, "error_message": "tunnel connection failed: connect refused"}) == "remote_timeout_or_disconnect"


def test_classifies_cann_env_error():
    ev = {"error_message": "ModuleNotFoundError: No module named 'tbe'\nGEInitialize failed"}
    assert classify_verdict(ev) == "cann_env_runtime"


def test_is_infra_failure_for_remote_and_cann_only():
    assert is_infra_failure({"error_message": "remote timeout after 600s"})
    assert is_infra_failure({"error_message": "ModuleNotFoundError: No module named 'tbe'"})
    assert not is_infra_failure({"compiled": False, "error_message": "triton.CompilationError"})
    assert not is_infra_failure({"correct": False, "error_message": "Validation failed: output mismatch"})


def test_classifies_aicore_device_fault_kernel_timeout():
    # 507014: our kernel is too slow -> aicore watchdog. NOT a correctness failure.
    ev = {"compiled": False, "correct": False,
          "error_message": ("NPU function error: AclrtSynchronizeDeviceWithTimeout, error code is 507014\n"
                            "The aicore execution times out.\n"
                            "wait for compute device to finish failed, runtime result = 507014.")}
    assert classify_verdict(ev) == "aicore_device_fault"
    assert is_infra_failure(ev)


def test_classifies_aicore_device_fault_reference_crash():
    # 507015: torch reference crashed during timing -> infra, not our kernel's fault.
    ev = {"compiled": True, "correct": False,
          "error_message": ("Reference timing failed: ... error code is 507015\n"
                            "The aicore execution is abnormal.\n"
                            "wait for compute device to finish failed, runtime result = 507015.")}
    assert classify_verdict(ev) == "aicore_device_fault"
    assert is_infra_failure(ev)


def test_correct_kernel_with_reference_perf_crash_still_passes():
    # correctness already established (5/5); a perf-phase reference crash must NOT reclassify away the pass.
    ev = {"compiled": True, "correct": True, "decoy_kernel": False,
          "error_message": "Reference timing failed: ... 507015 ... wait for compute device to finish failed"}
    assert classify_verdict(ev) == "pass"


def test_output_mismatch_not_misclassified_as_aicore():
    ev = {"compiled": True, "correct": False, "decoy_kernel": False,
          "error_message": "Validation failed: output mismatch:\n  pass_rate=37.544359%"}
    assert classify_verdict(ev) == "output_mismatch"


def test_feedback_hint_boundary_for_high_pass_rate():
    from geak.verdicts import feedback_hint
    ev = {"compiled": True, "correct": False, "decoy_kernel": False,
          "failure_category": "output_mismatch",
          "error_message": "Validation failed: output mismatch:\n  pass_rate=95.503813%\n  failed_close_count=754335/16777216"}
    h = feedback_hint(ev)
    assert "BOUNDARY" in h.upper() or "PADDING" in h.upper()
    assert "95.5" in h
    assert "pass_rate=95.503813%" in h  # original detail preserved


def test_feedback_hint_fp16_signature_for_mid_pass_rate():
    from geak.verdicts import feedback_hint
    ev = {"compiled": True, "correct": False, "decoy_kernel": False,
          "failure_category": "output_mismatch",
          "error_message": "Validation failed: output mismatch:\n  pass_rate=37.544359%"}
    h = feedback_hint(ev)
    assert "fp16" in h.lower()               # names the fp16 root cause
    assert "ieee" in h.lower() and "input_precision" in h.lower()  # the fix
    assert "37.5" in h


def test_feedback_hint_structural_for_very_low_pass_rate():
    from geak.verdicts import feedback_hint
    ev = {"compiled": True, "correct": False, "decoy_kernel": False,
          "failure_category": "output_mismatch",
          "error_message": "Validation failed: output mismatch:\n  pass_rate=3.10%"}
    h = feedback_hint(ev)
    assert "structural" in h.lower() or "index" in h.lower()


def test_feedback_hint_ub_overflow():
    from geak.verdicts import feedback_hint
    ev = {"failure_category": "ub_overflow", "error_message": "error: ub overflow, requires ... bits"}
    h = feedback_hint(ev)
    assert "BLOCK" in h.upper()


def test_feedback_hint_passthrough_when_no_rule():
    from geak.verdicts import feedback_hint
    ev = {"failure_category": "pass", "correct": True, "error_message": ""}
    assert feedback_hint(ev) == ""
