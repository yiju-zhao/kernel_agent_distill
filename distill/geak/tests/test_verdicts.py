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
