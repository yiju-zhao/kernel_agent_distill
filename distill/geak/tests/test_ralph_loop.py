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
