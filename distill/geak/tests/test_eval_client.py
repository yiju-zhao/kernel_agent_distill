import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from geak.eval_client import build_request, parse_response

def test_build_request_has_required_fields():
    req = build_request(ref="R", kernel="K", task_id="t1", entry_point="Model",
                        reference_backend="pytorch")
    for k in ("task_id", "reference_code", "kernel_code", "entry_point", "backend",
              "reference_backend", "workflow"):
        assert k in req
    assert req["backend"] == "triton" and req["workflow"] == "kernelbench"
    assert req["reference_backend"] == "pytorch"

def test_parse_response_normalizes():
    diff_payload = {"max_abs_err": 1.0, "n_mismatch": 5, "frac_mismatch": 0.5, "first_bad_index": 2}
    raw = {"decoy_kernel": True, "correctness": True, "speedup": 2.5, "compiled": True,
           "metadata": {"ast_violations": ["line 9: F.linear"], "diff": diff_payload}}
    r = parse_response(raw)
    assert r["ast_compliant"] is False and r["correct"] is True and r["speedup"] == 2.5
    assert r["ast_violations"] == ["line 9: F.linear"]
    assert r["diff"] == diff_payload
    assert r["diff"]["max_abs_err"] == 1.0
