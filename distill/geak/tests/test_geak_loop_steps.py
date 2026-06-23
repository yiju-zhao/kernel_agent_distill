import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import geak_loop as gl

PASS_CODE = "```python\nclass ModelNew:\n    pass\n```"

def test_generate_candidate_extracts_code():
    cand = gl.generate_candidate([{"role": "user", "content": "go"}],
                                 ask_fn=lambda m: (PASS_CODE, None),
                                 preflight_fn=lambda code: {"status": "passed", "violations": []})
    assert "class ModelNew" in cand["code"]
    assert cand["ev_local"] is None   # preflight passed -> needs remote eval

def test_generate_candidate_preflight_fail_yields_local_verdict():
    cand = gl.generate_candidate([{"role": "user", "content": "go"}],
                                 ask_fn=lambda m: (PASS_CODE, None),
                                 preflight_fn=lambda code: {"status": "failed",
                                                            "violations": ["uses torch.relu"]})
    assert cand["ev_local"] is not None
    assert cand["ev_local"]["ast_compliant"] is False

def test_generate_candidate_ask_error_yields_local_verdict():
    def boom(m): raise RuntimeError("opus down")
    cand = gl.generate_candidate([{"role": "user", "content": "go"}], ask_fn=boom)
    assert cand["ev_local"] is not None
    assert cand["ev_local"]["failure_category"] == "ask_error"

def test_apply_candidate_marks_solved_on_strict_pass():
    state = {"messages": [{"role": "user", "content": "go"}],
             "best": gl._empty_best(), "first_correct": None}
    cand = {"text": PASS_CODE, "code": "class ModelNew: pass", "preflight": {"status": "passed"}}
    out = gl.apply_candidate(state, cand, {"correct": True, "ast_compliant": True,
                                           "speedup": 2.0}, goal="correct")
    assert out["strict"] is True and out["solved"] is True
    assert state["best"]["correct"] is True and state["best"]["speedup"] == 2.0

def test_apply_candidate_records_round_index():
    state = {"messages": [{"role": "user", "content": "go"}],
             "best": gl._empty_best(), "first_correct": None}
    cand = {"text": "ok", "code": "class ModelNew: pass", "preflight": {"status": "passed"}}
    gl.apply_candidate(state, cand, {"correct": True, "ast_compliant": True, "speedup": 1.0},
                       goal="correct", round_index=2)
    assert state["best"]["round"] == 2
    assert state["best"]["rounds_to_correct"] == 2
    assert state["first_correct"] == 2

def test_apply_candidate_appends_feedback_on_failure():
    state = {"messages": [{"role": "user", "content": "go"}],
             "best": gl._empty_best(), "first_correct": None}
    cand = {"text": "bad attempt", "code": "x", "preflight": {"status": "passed"}}
    out = gl.apply_candidate(state, cand, {"correct": False, "ast_compliant": True,
                                           "error_message": "output mismatch"}, goal="correct")
    assert out["solved"] is False and out["feedback_text"]
    assert state["messages"][-1]["role"] == "user"      # feedback appended for next round
    assert state["messages"][-2]["role"] == "assistant"
