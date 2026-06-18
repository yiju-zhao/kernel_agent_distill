import argparse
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
