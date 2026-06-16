import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from geak.reflector import build_feedback
from geak.eval_client import parse_response

def test_ast_violation_surfaced():
    ev = {"compiled": True, "correct": True, "decoy_kernel": True, "speedup": None,
          "error_message": "Type 3: forbidden torch op",
          "ast_violations": ["line 65: self.conv_transpose(...)"],
          "diff": None}
    msg = build_feedback(ev)
    assert "self.conv_transpose" in msg and ("65" in msg)
    assert "triton" in msg.lower()

def test_numerical_diff_surfaced():
    ev = {"compiled": True, "correct": False, "decoy_kernel": False, "speedup": None,
          "ast_violations": None,
          "diff": {"max_abs_err": 0.0312, "n_mismatch": 41, "frac_mismatch": 0.04, "first_bad_index": 7},
          "error_message": None}
    msg = build_feedback(ev)
    assert "0.0312" in msg or "3.12e-02" in msg or "max_abs_err" in msg
    assert "7" in msg


def test_numerical_diff_only_failure_uses_output_mismatch_category():
    ev = {"compiled": True, "correct": False, "decoy_kernel": False, "speedup": None,
          "ast_violations": None,
          "diff": {"max_abs_err": 0.0312, "n_mismatch": 41, "frac_mismatch": 0.04, "first_bad_index": 7},
          "error_message": None}
    msg = build_feedback(ev)
    assert "failure_category: output_mismatch" in msg
    assert "0.0312" in msg or "max_abs_err" in msg

def test_compile_error_surfaced():
    ev = {"compiled": False, "correct": None, "decoy_kernel": None,
          "ast_violations": None, "diff": None,
          "error_message": "triton.CompilationError: invalid use of tl.dot"}
    msg = build_feedback(ev)
    assert "CompilationError" in msg or "tl.dot" in msg

def test_reflector_consumes_eval_client_output():
    """Cross-file contract: parse_response output flows correctly into build_feedback."""
    raw = {
        "decoy_kernel": True,
        "correctness": True,
        "speedup": None,
        "compiled": True,
        "metadata": {"ast_violations": ["line 65: self.conv_transpose(...)"]}
    }
    ev = parse_response(raw)
    msg = build_feedback(ev)
    # The violation text must appear, not a stale "correctness: None" line
    assert "self.conv_transpose" in msg, f"violation not surfaced; msg={msg!r}"
    assert "65" in msg, f"line number not surfaced; msg={msg!r}"
    assert "correctness: None" not in msg, "stale 'correctness' key leaked into output"


def test_reflector_gives_grid_limit_hint():
    ev = {"compiled": True, "correct": False, "decoy_kernel": False,
          "error_message": 'RuntimeError: grid should be less than 65536!'}
    msg = build_feedback(ev)
    assert "65536" in msg
    assert "split" in msg.lower() or "grid" in msg.lower()


def test_reflector_gives_decoy_forbidden_calls():
    ev = {"compiled": None, "correct": False, "decoy_kernel": True,
          "ast_violations": ["line 9: self.conv(x)", "line 10: torch.relu(y)"],
          "error_message": "Static preflight rejected forbidden compute"}
    msg = build_feedback(ev)
    assert "self.conv" in msg
    assert "torch.relu" in msg
    assert "@triton.jit" in msg


def test_reflector_surfaces_unknown_error_when_correct_not_false():
    ev = {"compiled": True, "correct": None, "decoy_kernel": False,
          "error_message": "unexpected evaluator status payload"}
    msg = build_feedback(ev)
    assert "failure_category: unknown" in msg
    assert "ERROR:" in msg
    assert "unexpected evaluator status payload" in msg
