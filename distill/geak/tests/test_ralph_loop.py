import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.ralph_loop import run_ralph_search
from geak.tracing import TraceRecorder


def test_ralph_search_carries_best_kernel_through_static_context(tmp_path):
    problem = {
        "name": "p1",
        "reference_code": "class Model: pass",
        "prompt_text": "write kernel",
        "entry_point": "Model",
        "op_signature": ["matmul"],
    }
    prompts = []
    responses = [
        ("analysis\n```python\nclass ModelNew:\n    pass\n# slow\n```", ""),
        ("analysis\n```python\nclass ModelNew:\n    pass\n# fast\n```", ""),
    ]

    def ask_fn(messages):
        prompts.append(json.dumps(messages))
        return responses.pop(0)

    def eval_fn(ref, code, task_id, entry_point):
        if "# slow" in code:
            return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 2.0}

    trace = TraceRecorder(
        root=tmp_path / "traces",
        run_id="ralph",
        teacher_backend="mock",
        skill_version="test",
        problem_set="mini",
        goal="fast",
        max_rounds=2,
    )

    result = run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {
            "snippets": [{"path": "external_refs/ref.md", "text": "Use aligned tiling."}],
            "external_skill_refs": [{"source_name": "s", "source_commit": "c", "source_path": "ref.md"}],
            "tool_queries": ["external_refs phase=optimize ops=matmul failure="],
        },
        trace_recorder=trace,
        max_iters=2,
        system_prompt="system",
    )

    assert result["best"]["speedup"] == 2.0
    assert "Current best kernel" in prompts[1]
    rounds = [json.loads(line) for line in (tmp_path / "traces" / "ralph" / "rounds.jsonl").read_text().splitlines()]
    assert len(rounds) == 2
    assert rounds[0]["context"]["external_skill_refs"][0]["source_path"] == "ref.md"


def test_ralph_search_records_ask_error_without_eval(tmp_path):
    problem = {"name": "p1", "reference_code": "class Model: pass", "prompt_text": "write kernel"}
    eval_calls = []

    def ask_fn(messages):
        raise RuntimeError("model unavailable")

    def eval_fn(ref, code, task_id, entry_point):
        eval_calls.append(task_id)
        return {"correct": True}

    result = run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {"snippets": [], "external_skill_refs": [], "tool_queries": []},
        max_iters=1,
        system_prompt="system",
    )

    assert result["rounds"][0]["verdict"]["failure_category"] == "ask_error"
    assert eval_calls == []


def test_ralph_search_records_eval_error_and_returns_state(tmp_path):
    problem = {"name": "p1", "reference_code": "class Model: pass", "prompt_text": "write kernel"}

    def ask_fn(messages):
        return "analysis\n```python\nclass ModelNew:\n    pass\n```", ""

    def eval_fn(ref, code, task_id, entry_point):
        raise RuntimeError("verifier unavailable")

    trace = TraceRecorder(
        root=tmp_path / "traces",
        run_id="ralph",
        teacher_backend="mock",
        skill_version="test",
        problem_set="mini",
        goal="fast",
        max_rounds=1,
    )

    result = run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {"snippets": [], "external_skill_refs": [], "tool_queries": []},
        trace_recorder=trace,
        max_iters=1,
        system_prompt="system",
    )

    assert result["rounds"][0]["verdict"]["failure_category"] == "eval_error"
    rounds = [json.loads(line) for line in (tmp_path / "traces" / "ralph" / "rounds.jsonl").read_text().splitlines()]
    assert len(rounds) == 1
    assert result["scoreboard"]["num_candidates"] == 1
    assert result["best"] == {}


def test_ralph_search_uses_previous_failure_category_for_context(tmp_path):
    problem = {"name": "p1", "reference_code": "class Model: pass", "prompt_text": "write kernel"}
    context_calls = []
    verdicts = [
        {"correct": False, "ast_compliant": True, "decoy_kernel": False, "failure_category": "static_decoy"},
        {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0},
    ]

    def ask_fn(messages):
        return "analysis\n```python\nclass ModelNew:\n    pass\n```", ""

    def eval_fn(ref, code, task_id, entry_point):
        return verdicts.pop(0)

    def kernelbook_context_fn(**kwargs):
        context_calls.append(kwargs)
        return {"snippets": [], "external_skill_refs": [], "tool_queries": []}

    run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=kernelbook_context_fn,
        max_iters=2,
        system_prompt="system",
    )

    assert context_calls[1]["failure"] == "static_decoy"


def test_ralph_search_returns_independent_best_copy(tmp_path):
    problem = {"name": "p1", "reference_code": "class Model: pass", "prompt_text": "write kernel"}
    responses = [
        ("analysis\n```python\nclass ModelNew:\n    pass\n# slow\n```", ""),
        ("analysis\n```python\nclass ModelNew:\n    pass\n# fast\n```", ""),
    ]

    def ask_fn(messages):
        return responses.pop(0)

    def eval_fn(ref, code, task_id, entry_point):
        if "# slow" in code:
            return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 2.0}

    result = run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {"snippets": [], "external_skill_refs": [], "tool_queries": []},
        max_iters=2,
        system_prompt="system",
    )

    original_best_trace_id = result["best"]["trace_id"]
    result["rounds"][1]["scoreboard"]["trace_id"] = "changed"
    assert result["best"]["trace_id"] == original_best_trace_id


def _ctx(**kwargs):
    return {"snippets": [], "external_skill_refs": [], "tool_queries": []}


def test_ralph_search_retries_infra_faults(tmp_path):
    # An aicore device fault (507015) is transient infra — the loop must retry the
    # eval, not record it as a correctness failure that burns the round.
    problem = {"name": "p1", "reference_code": "class Model: pass",
               "prompt_text": "go", "entry_point": "Model", "op_signature": ["conv"]}
    responses = [("a\n```python\nclass ModelNew:\n    pass\n```", "")]
    calls = {"n": 0}

    def ask_fn(messages):
        return responses.pop(0)

    def eval_fn(ref, code, task_id, entry_point):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"correct": False,
                    "error_message": "wait for compute device to finish failed, runtime result = 507015."}
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}

    trace = TraceRecorder(root=tmp_path / "traces", run_id="ralph", teacher_backend="mock",
                          skill_version="t", problem_set="m", goal="correct", max_rounds=1)
    result = run_ralph_search(problem, ask_fn, eval_fn, kernelbook_context_fn=_ctx,
                              trace_recorder=trace, max_iters=1, system_prompt="s")
    assert calls["n"] == 2  # retried once past the infra fault
    assert result["best"].get("speedup") == 1.0  # the retry's correct verdict won


def test_ralph_search_does_not_retry_real_failures(tmp_path):
    # A genuine output mismatch is NOT infra — must not be retried.
    problem = {"name": "p1", "reference_code": "class Model: pass",
               "prompt_text": "go", "entry_point": "Model", "op_signature": ["conv"]}
    responses = [("a\n```python\nclass ModelNew:\n    pass\n```", "")]
    calls = {"n": 0}

    def ask_fn(messages):
        return responses.pop(0)

    def eval_fn(ref, code, task_id, entry_point):
        calls["n"] += 1
        return {"correct": False, "decoy_kernel": False,
                "error_message": "Validation failed: output mismatch:\n  pass_rate=37.5%"}

    trace = TraceRecorder(root=tmp_path / "traces", run_id="ralph", teacher_backend="mock",
                          skill_version="t", problem_set="m", goal="correct", max_rounds=1)
    run_ralph_search(problem, ask_fn, eval_fn, kernelbook_context_fn=_ctx,
                     trace_recorder=trace, max_iters=1, system_prompt="s")
    assert calls["n"] == 1  # real failure: no retry
