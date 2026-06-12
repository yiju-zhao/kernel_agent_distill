from npu_verify.mapper import map_evaluation_result


def test_compile_fail():
    v = map_evaluation_result({"compiled": False, "correctness": None, "decoy_kernel": False,
                               "metadata": {"compilation_error": "TritonError: bad ptr"}})
    assert v["compiled"] is False
    assert v["correct"] is None
    assert "bad ptr" in v["error_message"]


def test_correctness_fail_surfaces_detail():
    ev = {"compiled": True, "correctness": False, "decoy_kernel": False, "speedup": 0.0,
          "metadata": {"correctness_detail": "max_abs_err=1.2e-01 failed_close_count=37/1024 Position[5]...",
                       "max_difference": ["0.120000"]}}
    v = map_evaluation_result(ev)
    assert v["correct"] is False
    assert v["ast_compliant"] is True
    assert "max_abs_err" in v["error_message"]          # rich locality text passed through
    assert v["diff"] == {"max_abs_err": 0.12}


def test_pass_with_speedup():
    v = map_evaluation_result({"compiled": True, "correctness": True, "decoy_kernel": False,
                               "speedup": 1.8, "metadata": {}})
    assert v["correct"] is True and v["ast_compliant"] is True
    assert v["speedup"] == 1.8
    assert v["error_message"] is None


def test_decoy_sets_ast_noncompliant():
    v = map_evaluation_result({"compiled": True, "correctness": True, "decoy_kernel": True,
                               "speedup": 2.0, "metadata": {}})
    assert v["decoy_kernel"] is True
    assert v["ast_compliant"] is False
