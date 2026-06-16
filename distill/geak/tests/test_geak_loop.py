import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from geak.geak_loop import run_problem

PROB = {"name": "12_Gemm_Multiply_LeakyReLU", "reference_code": "ref", "prompt_text": "do it",
        "entry_point": "Model", "idx": 0}

def _ask_factory(scripted):
    calls = {"n": 0}
    def ask(messages):
        i = min(calls["n"], len(scripted) - 1); calls["n"] += 1
        return scripted[i], ""      # (text, thinking)
    return ask, calls

def test_correctness_phase_then_optimize_keeps_fastest():
    # round 0 fails (not compliant), round 1 correct+compliant @1.2x,
    # optimize round 0 gives @2.0x (faster), optimize round 1 gives @1.7x (slower than 2.0x).
    # The loop must keep fastest (2.0x), not last (1.7x).
    ask, _ = _ask_factory(["```python\nclass ModelNew\n# v0\n```",
                           "```python\nclass ModelNew\n# v1\n```",
                           "```python\nclass ModelNew\n# v2 autotuned\n```",
                           "```python\nclass ModelNew\n# v3 slower\n```"])
    evals = iter([
        # correctness round 0 — fails
        {"correct": False, "ast_compliant": False, "speedup": None, "compiled": True,
         "decoy_kernel": True, "ast_violations": ["line 9: F.linear"], "diff": None, "error_message": None},
        # correctness round 1 — solved @1.2x
        {"correct": True, "ast_compliant": True, "speedup": 1.2, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
        # optimize round 0 — faster @2.0x
        {"correct": True, "ast_compliant": True, "speedup": 2.0, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
        # optimize round 1 — slower @1.7x (should NOT replace the 2.0x best)
        {"correct": True, "ast_compliant": True, "speedup": 1.7, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
    ])
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return next(evals)
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: ["TPL"], n_correct=5, m_optimize=2)
    assert res["best"]["correct"] and res["best"]["ast_compliant"]
    assert res["best"]["speedup"] == 2.0, f"expected 2.0 (fastest), got {res['best']['speedup']}"
    assert res["best"]["rounds_to_correct"] == 1

def test_optimize_rejects_faster_but_incorrect():
    # correctness round 0 solved @1.5x, optimize round 0 produces 9.9x but wrong — must be rejected
    ask, _ = _ask_factory(["```python\nclass ModelNew\n# v1\n```",
                           "```python\nclass ModelNew\n# v2 fast but wrong\n```"])
    evals = iter([
        # correctness round 0 — solved
        {"correct": True, "ast_compliant": True, "speedup": 1.5, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
        # optimize round 0 — incorrect, must be rejected
        {"correct": False, "ast_compliant": True, "speedup": 9.9, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": {"max_abs_err": 1.0, "n_mismatch": 5,
         "frac_mismatch": 0.1, "first_bad_index": 3}, "error_message": None},
    ])
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return next(evals)
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: [], n_correct=5, m_optimize=1)
    assert res["best"]["speedup"] == 1.5          # the 9.9x incorrect candidate was rejected


def test_optimize_ask_failure_records_metadata():
    calls = {"n": 0}
    def ask(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            return "```python\nclass ModelNew\n# solved\n```", ""
        raise TimeoutError("opus timed out")
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 1.0, "compiled": True,
                "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None}
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: [], n_correct=1, m_optimize=1)
    rec = res["rounds"][1]
    assert rec["phase"] == "optimize"
    assert rec["eval"] is None
    assert rec["kernel_code"] is None
    assert rec["preflight"] is None
    assert rec["failure_category"] == "ask_error"
    assert rec["feedback_text"] is None
    assert rec["opus_error"] == "opus timed out"


def test_ask_failure_does_not_propagate():
    PROB = {"name":"x_Gemm","reference_code":"ref","prompt_text":"do it","entry_point":"Model","idx":0}
    def ask_raises(messages): raise TimeoutError("opus timed out")
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        raise AssertionError("eval should not be reached when ask fails")
    res = run_problem(PROB, ask_raises, eval_fn, retrieve_fn=lambda n: [], n_correct=5, m_optimize=2)
    assert res["best"]["correct"] is False          # graceful, no exception
    assert res["name"] == "x_Gemm"
    assert res["rounds"][0]["preflight"] is None
    assert res["rounds"][0]["failure_category"] == "ask_error"
    assert res["rounds"][0]["feedback_text"] is None

def test_eval_failure_does_not_propagate():
    PROB = {"name":"y_Matmul","reference_code":"ref","prompt_text":"do it","entry_point":"Model","idx":1}
    calls={"n":0}
    def ask(messages):
        calls["n"]+=1; return "```python\nclass ModelNew\n```", ""
    def eval_raises(ref, code, task_id, entry_point, reference_backend="pytorch"):
        raise ConnectionError("10908 down")
    res = run_problem(PROB, ask, eval_raises, retrieve_fn=lambda n: [], n_correct=3, m_optimize=1)
    assert res["best"]["correct"] is False
    assert calls["n"] >= 1                            # it kept generating across the n_correct rounds


def test_goal_correct_stops_at_first_strict_pass():
    ask, calls = _ask_factory(["```python\nclass ModelNew:\n    pass\n# ok\n```",
                               "```python\nclass ModelNew:\n    pass\n# should not be asked\n```"])
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 0.8, "compiled": True,
                "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None}
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: [], goal="correct", max_rounds=5)
    assert calls["n"] == 1
    assert res["goal"] == "correct"
    assert res["best"]["correct"] is True
    assert res["best"]["rounds_to_correct"] == 0


def test_goal_fast_keeps_best_and_feedbacks_bad_candidate():
    seen = []
    scripted = ["```python\nclass ModelNew:\n    pass\n# correct slow\n```",
                "```python\nclass ModelNew:\n    pass\n# fast wrong\n```",
                "```python\nclass ModelNew:\n    pass\n# faster correct\n```"]
    calls = {"n": 0}
    def ask(messages):
        seen.append([m.copy() for m in messages])
        i = calls["n"]; calls["n"] += 1
        return scripted[i], ""
    evals = iter([
        {"correct": True, "ast_compliant": True, "speedup": 1.0, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
        {"correct": False, "ast_compliant": True, "speedup": 9.9, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": {"max_abs_err": 1.0},
         "error_message": "wrong output"},
        {"correct": True, "ast_compliant": True, "speedup": 2.0, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
    ])
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return next(evals)
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: [], goal="fast", max_rounds=3)
    assert res["best"]["speedup"] == 2.0
    assert res["best"]["rounds_to_correct"] == 0
    assert res["best"]["rounds_to_best"] == 2
    assert any("previous best correct kernel is retained" in m["content"]
               for m in seen[2] if m["role"] == "user")


def test_preflight_failure_skips_eval_and_records_metadata():
    ask, calls = _ask_factory(["```python\nclass ModelNew:\n    def forward(self, x):\n        return torch.relu(x)\n```"])
    eval_calls = {"n": 0}
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        eval_calls["n"] += 1
        return {"correct": True, "ast_compliant": True, "speedup": 1.0}
    def preflight_fn(code):
        return {"status": "failed", "violations": [{"line": 3, "text": "torch.relu(x)"}]}
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda name, ref=None: [], goal="correct", max_rounds=1, preflight_fn=preflight_fn)
    assert eval_calls["n"] == 0
    assert res["rounds"][0]["preflight"]["status"] == "failed"
    assert res["rounds"][0]["failure_category"] == "static_decoy"


def test_retrieve_gets_reference_code():
    seen = {}
    ask, calls = _ask_factory(["```python\nclass ModelNew\n```"])
    def retrieve_fn(name, reference_code=None):
        seen["name"] = name
        seen["reference_code"] = reference_code
        return ["TPL"]
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 1.0, "compiled": True, "decoy_kernel": False}
    run_problem(PROB, ask, eval_fn, retrieve_fn=retrieve_fn, goal="correct", max_rounds=1)
    assert seen["name"] == PROB["name"]
    assert seen["reference_code"] == PROB["reference_code"]


def test_goal_ask_failure_records_metadata():
    def ask_raises(messages):
        raise TimeoutError("opus timed out")
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        raise AssertionError("eval should not be reached when ask fails")
    res = run_problem(PROB, ask_raises, eval_fn, retrieve_fn=lambda n: [], goal="correct", max_rounds=1)
    rec = res["rounds"][0]
    assert rec["eval"] is None
    assert rec["kernel_code"] is None
    assert rec["preflight"] is None
    assert rec["failure_category"] == "ask_error"
    assert rec["feedback_text"] is None
    assert rec["opus_error"] == "opus timed out"


def test_two_arg_retrieve_type_error_propagates():
    ask, calls = _ask_factory(["```python\nclass ModelNew:\n    pass\n```"])
    retrieve_calls = {"n": 0}
    def retrieve_fn(name, reference_code=None):
        retrieve_calls["n"] += 1
        raise TypeError("internal")
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 1.0}
    try:
        run_problem(PROB, ask, eval_fn, retrieve_fn=retrieve_fn, goal="correct", max_rounds=1)
    except TypeError as e:
        assert str(e) == "internal"
    else:
        raise AssertionError("internal TypeError should propagate")
    assert retrieve_calls["n"] == 1


def test_one_arg_retrieve_still_works():
    seen = {}
    ask, calls = _ask_factory(["```python\nclass ModelNew:\n    pass\n```"])
    def retrieve_fn(name):
        seen["name"] = name
        return ["TPL"]
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 1.0, "compiled": True, "decoy_kernel": False}
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=retrieve_fn, goal="correct", max_rounds=1)
    assert seen["name"] == PROB["name"]
    assert res["best"]["correct"] is True
