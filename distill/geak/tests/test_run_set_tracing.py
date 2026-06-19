import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak import run_set


def test_add_args_includes_trace_flags():
    parser = argparse.ArgumentParser()
    run_set.add_args(parser)
    args = parser.parse_args([
        "--trace-root", "/tmp/traces",
        "--run-id", "abc",
        "--skill-version", "triton_ascend@v4",
        "--teacher-backend", "codex",
    ])
    assert args.trace_root == "/tmp/traces"
    assert args.run_id == "abc"
    assert args.skill_version == "triton_ascend@v4"
    assert args.teacher_backend == "codex"


def test_run_set_scopes_trace_context_from_reference_code(tmp_path, monkeypatch):
    problems = tmp_path / "problems.jsonl"
    problems.write_text(json.dumps({
        "name": "conv_problem",
        "reference_code": "import torch.nn as nn\nself.conv = nn.Conv2d(3, 4, 3)",
    }) + "\n")
    out_dir = tmp_path / "out"
    captured = {}

    def fake_run_problem(problem, ask_fn, eval_fn, retrieve_fn, **kwargs):
        captured["problem"] = problem
        captured["trace_context"] = kwargs["trace_context"]
        return {"best": {"correct": False}}

    monkeypatch.setattr(run_set, "run_problem", fake_run_problem)
    monkeypatch.setattr(sys, "argv", [
        "run_set",
        "--problems", str(problems),
        "--limit", "1",
        "--out-dir", str(out_dir),
        "--skill-version", "triton_ascend@test",
    ])

    run_set.main()

    assert "conv2d" in captured["trace_context"].get("op_signature", [])
    assert "conv2d" in captured["problem"].get("op_signature", [])
