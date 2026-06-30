import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.native_skill_runner import (
    build_claude_tap_command,
    native_skill_manifest,
    run_native_skill_teacher,
)
from geak.ralph_loop import run_ralph_search
from geak.run_native_skill_pilot import DEFAULT_SKILLS
from geak.tracing import TraceRecorder


def test_native_skill_manifest_requires_enabled_skills():
    with pytest.raises(ValueError, match="enabled_skills"):
        native_skill_manifest("ascendopgenagent_triton", "abc", [])


def test_default_native_skills_include_conv_specialist():
    assert "triton-ascend-conv" in DEFAULT_SKILLS


def test_build_claude_tap_command_wraps_base_command():
    assert build_claude_tap_command(["claude", "-p"], tap_client="codex") == [
        "claude-tap",
        "--tap-client",
        "codex",
        "--",
        "claude",
        "-p",
    ]


def test_run_native_skill_teacher_records_manifest_and_tap_trace(tmp_path):
    tap = tmp_path / "tap.jsonl"
    tap.write_text('{"session":"teacher trace"}\n')
    manifest = native_skill_manifest(
        "ascendopgenagent_triton",
        "abc",
        ["kernel-generator", "kernel-verifier"],
        runtime="claude-code",
    )
    problem = {
        "name": "p1",
        "reference_code": "class Model: pass",
        "prompt_text": "write kernel",
        "entry_point": "Model",
        "op_signature": ["matmul"],
    }

    def ask_fn(messages):
        return "analysis\n```python\nclass ModelNew:\n    pass\n```", ""

    def eval_fn(ref, code, task_id, entry_point):
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.3}

    def kernelbook_context_fn(**kwargs):
        return {
            "snippets": [{"path": "external_refs/ref.md", "text": "Use aligned tiling."}],
            "external_skill_refs": [{"source_name": "s", "source_commit": "c", "source_path": "ref.md"}],
            "tool_queries": ["external_refs phase=generate ops=matmul failure="],
        }

    trace = TraceRecorder(
        root=tmp_path / "traces",
        run_id="native",
        teacher_backend="claude-code",
        skill_version="native",
        problem_set="mini",
        goal="fast",
        max_rounds=1,
    )

    result = run_native_skill_teacher(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn,
        native_manifest=manifest,
        trace_recorder=trace,
        tap_trace_path=tap,
        max_iters=1,
    )

    assert result["best"]["speedup"] == 1.3
    rows = [
        json.loads(line)
        for line in (tmp_path / "traces" / "native" / "rounds.jsonl").read_text().splitlines()
    ]
    assert rows[0]["context"]["native_skill_manifest"] == manifest
    assert rows[0]["context"]["teacher_runtime"] == "claude-code"
    assert rows[0]["context"]["external_skill_refs"][0]["source_path"] == "ref.md"
    tap_ref = rows[0]["artifact_refs"]["tap_trace"]
    assert tap_ref["stored"] is True
    assert (tmp_path / "traces" / "native" / tap_ref["path"] / "tap.jsonl").exists()


def test_ralph_search_uses_callable_tap_trace_path(tmp_path):
    tap = tmp_path / "tap-round"
    tap.mkdir()
    (tap / "trace.sqlite3").write_text("tap trace")

    def ask_fn(messages):
        return "analysis\n```python\nclass ModelNew:\n    pass\n```", ""

    def eval_fn(ref, code, task_id, entry_point):
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}

    trace = TraceRecorder(
        root=tmp_path / "traces",
        run_id="callable_tap",
        teacher_backend="claude-code",
        skill_version="native",
        problem_set="mini",
        goal="fast",
        max_rounds=1,
    )

    run_ralph_search(
        {"name": "p1", "reference_code": "class Model: pass", "prompt_text": "write kernel"},
        ask_fn,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {"snippets": [], "external_skill_refs": [], "tool_queries": []},
        trace_recorder=trace,
        max_iters=1,
        tap_trace_path=lambda: tap,
    )

    rows = [
        json.loads(line)
        for line in (tmp_path / "traces" / "callable_tap" / "rounds.jsonl").read_text().splitlines()
    ]
    archived = tmp_path / "traces" / "callable_tap" / rows[0]["artifact_refs"]["tap_trace"]["path"]
    assert (archived / "trace.sqlite3").read_text() == "tap trace"
