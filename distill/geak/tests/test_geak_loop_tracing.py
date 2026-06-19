import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.geak_loop import run_problem
from geak.lesson_miner import mine_lessons
from geak.tracing import TraceRecorder


PROB = {
    "name": "x_Conv2d",
    "reference_code": "class Model: pass",
    "prompt_text": "write kernel",
    "entry_point": "Model",
    "idx": 0,
}


def test_goal_mode_records_trace_round(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="trace_run",
        teacher_backend="mock",
        skill_version="triton_ascend@test",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    def ask(messages):
        return "```python\nclass ModelNew:\n    pass\n```", "raw-events"

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}

    res = run_problem(
        PROB,
        ask,
        eval_fn,
        retrieve_fn=lambda name, ref=None: ["template text"],
        goal="correct",
        max_rounds=1,
        trace_recorder=recorder,
        trace_context={"core_skill_version": "triton_ascend@test"},
    )

    assert res["best"]["correct"] is True
    rounds_path = tmp_path / "trace_run" / "rounds.jsonl"
    rows = [json.loads(line) for line in rounds_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["problem"]["name"] == "x_Conv2d"
    assert rows[0]["context"]["core_skill_version"] == "triton_ascend@test"
    assert rows[0]["context"]["static_snippets"] == ["template text"]
    assert rows[0]["verdict"]["correct"] is True
    assert rows[0]["raw_event_ref"]["stored"] is True
    prompt_ref = rows[0]["artifact_refs"]["prompt"]
    prompt_text = (tmp_path / "trace_run" / prompt_ref).read_text()
    assert "write kernel" in prompt_text
    assert "template text" in prompt_text


def test_goal_mode_traces_context_op_signature_when_problem_lacks_it(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="trace_context_op_signature",
        teacher_backend="mock",
        skill_version="triton_ascend@test",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    def ask(messages):
        return "```python\nclass ModelNew:\n    pass\n```", "raw-events"

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}

    run_problem(
        PROB,
        ask,
        eval_fn,
        retrieve_fn=lambda name, ref=None: [],
        goal="correct",
        max_rounds=1,
        trace_recorder=recorder,
        trace_context={"core_skill_version": "skill", "op_signature": ["convtranspose2d"]},
    )

    rounds_path = tmp_path / "trace_context_op_signature" / "rounds.jsonl"
    rows = [json.loads(line) for line in rounds_path.read_text().splitlines()]
    assert rows[0]["problem"]["op_signature"] == ["convtranspose2d"]


def test_goal_mode_traces_ask_error(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="trace_ask_error",
        teacher_backend="mock",
        skill_version="triton_ascend@test",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    def ask(messages):
        raise TimeoutError("opus timed out")

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        raise AssertionError("eval_fn should not run when ask fails")

    res = run_problem(
        PROB,
        ask,
        eval_fn,
        retrieve_fn=lambda name, ref=None: ["template text"],
        goal="correct",
        max_rounds=1,
        trace_recorder=recorder,
    )

    assert res["best"]["correct"] is False
    rounds_path = tmp_path / "trace_ask_error" / "rounds.jsonl"
    rows = [json.loads(line) for line in rounds_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["verdict"]["failure_category"] == "ask_error"
    assert rows[0]["verdict"]["error_message"] == "opus timed out"
    prompt_ref = rows[0]["artifact_refs"]["prompt"]
    prompt_text = (tmp_path / "trace_ask_error" / prompt_ref).read_text()
    assert "write kernel" in prompt_text
    assert "template text" in prompt_text


def test_goal_mode_does_not_store_empty_raw_events(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="trace_empty_raw_events",
        teacher_backend="mock",
        skill_version="triton_ascend@test",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    def ask(messages):
        return "```python\nclass ModelNew:\n    pass\n```", ""

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}

    res = run_problem(
        PROB,
        ask,
        eval_fn,
        retrieve_fn=lambda name, ref=None: ["template text"],
        goal="correct",
        max_rounds=1,
        trace_recorder=recorder,
    )

    assert res["best"]["correct"] is True
    rounds_path = tmp_path / "trace_empty_raw_events" / "rounds.jsonl"
    rows = [json.loads(line) for line in rounds_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["raw_event_ref"]["stored"] is False


def test_goal_mode_traces_classified_evaluator_failure_for_lesson_mining(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="trace_failed_to_fixed",
        teacher_backend="mock",
        skill_version="triton_ascend@test",
        problem_set="mini",
        goal="correct",
        max_rounds=2,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    answers = iter([
        "```python\nclass ModelNew:\n    pass\n```",
        "```python\nclass ModelNew:\n    pass\n```",
    ])
    verdicts = iter([
        {
            "correct": False,
            "ast_compliant": True,
            "decoy_kernel": False,
            "diff": {"max_abs_err": 1.0},
        },
        {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0},
    ])

    def ask(messages):
        return next(answers), "raw-events"

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return next(verdicts)

    res = run_problem(
        PROB,
        ask,
        eval_fn,
        retrieve_fn=lambda name, ref=None: ["template text"],
        goal="correct",
        max_rounds=2,
        trace_recorder=recorder,
    )

    assert res["best"]["correct"] is True
    rounds_path = tmp_path / "trace_failed_to_fixed" / "rounds.jsonl"
    rows = [json.loads(line) for line in rounds_path.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["verdict"]["failure_category"] == "output_mismatch"

    lessons = mine_lessons(rounds_path)
    assert len(lessons) == 1
    assert lessons[0]["scope"]["failures"] == ["output_mismatch"]
