import json
import os
import stat
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.codex_goal import CodexTapSession, extract_codex_session_id, run_codex_goal_search
from geak.codex_goal import build_initial_prompt
from geak.native_skill_runner import native_skill_manifest
from geak.tracing import TraceRecorder


def test_extract_codex_session_id_from_stderr():
    session_id = "12345678-1234-1234-1234-123456789abc"

    assert extract_codex_session_id(f"noise\nsession id: {session_id}\n") == session_id
    assert extract_codex_session_id("no session here") is None


def test_codex_tap_session_defaults_to_workspace_write_sandbox(tmp_path):
    session = CodexTapSession(tap_bin="claude-tap", trace_root=tmp_path / "runs")

    assert session.initial_args[session.initial_args.index("--sandbox") + 1] == "workspace-write"
    assert "--sandbox" not in session.resume_args


def test_codex_tap_session_closes_stdin(monkeypatch, tmp_path):
    def fake_run(command, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL
        out_idx = command.index("--output-last-message") + 1
        with open(command[out_idx], "w", encoding="utf-8") as f:
            f.write("```python\nclass ModelNew: pass\n```\n")
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="",
            stderr="session id: 12345678-1234-1234-1234-123456789abc\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    session = CodexTapSession(tap_bin="claude-tap", trace_root=tmp_path / "runs")

    response, _ = session.run("prompt")

    assert "ModelNew" in response
    assert session.session_id == "12345678-1234-1234-1234-123456789abc"


def test_codex_tap_session_wraps_initial_and_resume_commands(tmp_path):
    tap = tmp_path / "fake_claude_tap.py"
    tap.write_text(
        """#!/usr/bin/env python3
import json
import os
import pathlib
import sys

run_dir = pathlib.Path(os.environ["FAKE_TAP_LOG_DIR"])
run_dir.mkdir(parents=True, exist_ok=True)
idx = len(list(run_dir.glob("cmd_*.json")))
(run_dir / f"cmd_{idx}.json").write_text(json.dumps(sys.argv[1:]))
out_idx = sys.argv.index("--output-last-message") + 1
pathlib.Path(sys.argv[out_idx]).write_text("```python\\nclass ModelNew: pass\\n```\\n")
print("session id: 12345678-1234-1234-1234-123456789abc", file=sys.stderr)
""",
        encoding="utf-8",
    )
    tap.chmod(tap.stat().st_mode | stat.S_IXUSR)
    log_dir = tmp_path / "tap-log"

    session = CodexTapSession(
        tap_bin=tap,
        trace_root=tmp_path / "runs",
        initial_args=["exec", "--model", "gpt-test", "{prompt}"],
        resume_args=["exec", "resume", "--model", "gpt-test", "{session_id}", "{prompt}"],
        extra_env={"FAKE_TAP_LOG_DIR": str(log_dir)},
    )

    session.run("initial prompt")
    session.run("resume prompt", resume=True)

    initial = json.loads((log_dir / "cmd_0.json").read_text())
    resumed = json.loads((log_dir / "cmd_1.json").read_text())
    assert initial[:7] == [
        "--tap-client",
        "codex",
        "--tap-no-live",
        "--tap-no-open",
        "--tap-no-update-check",
        "--tap-max-traces",
        "0",
    ]
    assert initial[8:10] == ["exec", "--output-last-message"]
    assert "initial prompt" in initial
    assert resumed[8:11] == ["exec", "resume", "--output-last-message"]
    assert "12345678-1234-1234-1234-123456789abc" in resumed
    assert "resume prompt" in resumed


def test_initial_prompt_includes_hardware_profile():
    prompt = build_initial_prompt(
        {"name": "p1", "prompt_text": "write kernel", "reference_code": "class Model: pass"},
        "system",
        {"snippets": []},
        board=type("Board", (), {"best": None, "summary": lambda self: {}})(),
        hardware_profile={
            "name": "Ascend910_9362",
            "backend": "ascend",
            "dsl": "triton_ascend",
            "grid_limit": 65535,
            "notes": ["Prefer hardware-aware tiling."],
        },
    )

    assert "Hardware profile:" in prompt
    assert "Ascend910_9362" in prompt
    assert "grid_limit: 65535" in prompt
    assert "Prefer hardware-aware tiling." in prompt


def test_initial_prompt_names_conv_native_skill():
    prompt = build_initial_prompt(
        {"name": "p1", "prompt_text": "write conv2d kernel", "reference_code": "class Model: pass"},
        "system",
        {"snippets": []},
        board=type("Board", (), {"best": None, "summary": lambda self: {}})(),
    )

    assert "`triton-ascend-conv`" in prompt


def test_run_codex_goal_search_resumes_until_patience_stop(tmp_path):
    class FakeSession:
        session_id = "12345678-1234-1234-1234-123456789abc"

        def __init__(self):
            self.calls = []
            self.trace_dir = tmp_path / "tap-round"
            self.trace_dir.mkdir()
            (self.trace_dir / "traces.sqlite3").write_text("trace")

        def run(self, prompt, resume=False):
            self.calls.append({"prompt": prompt, "resume": resume})
            return "```python\nclass ModelNew: pass\n```", None

        def tap_trace_path(self):
            return self.trace_dir

    evals = [
        {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.2},
        {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.1},
    ]

    def eval_fn(ref, code, task_id, entry_point):
        return evals.pop(0)

    problem = {
        "name": "conv",
        "reference_code": "class Model: pass",
        "prompt_text": "optimize conv",
        "entry_point": "Model",
        "op_signature": ["conv2d"],
    }
    manifest = native_skill_manifest(
        "ascendopgenagent_triton",
        "abc",
        ["kernel-generator", "kernel-verifier", "latency-optimizer"],
        runtime="codex",
    )
    trace = TraceRecorder(
        root=tmp_path / "traces",
        run_id="codex_goal",
        teacher_backend="codex",
        skill_version="native",
        problem_set="mini",
        goal="goal",
        max_rounds=3,
    )
    session = FakeSession()

    result = run_codex_goal_search(
        problem,
        session,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {
            "snippets": [{"path": "external_refs/ref.md", "text": "tile conv carefully"}],
            "external_skill_refs": [{"source_path": "ref.md"}],
            "tool_queries": ["q"],
        },
        native_manifest=manifest,
        trace_recorder=trace,
        safety_max_evals=3,
        patience=1,
        kernelbook_root=tmp_path / "kernelbook",
        run_id="codex_goal",
        hardware_profile={"name": "Ascend910_9362", "backend": "ascend", "dsl": "triton_ascend"},
    )

    assert result["stop_reason"] == "patience"
    assert result["best"]["speedup"] == 1.2
    assert session.calls[0]["resume"] is False
    assert session.calls[0]["prompt"].startswith("/goal ")
    assert "produce exactly one candidate implementation and then stop" in session.calls[0]["prompt"]
    assert session.calls[1]["resume"] is True
    assert "Continue the active /goal" in session.calls[1]["prompt"]
    assert "produce exactly one revised complete Python implementation and then stop" in session.calls[1]["prompt"]

    rows = [
        json.loads(line)
        for line in (tmp_path / "traces" / "codex_goal" / "rounds.jsonl").read_text().splitlines()
    ]
    assert rows[0]["context"]["native_skill_manifest"] == manifest
    assert rows[0]["context"]["hardware_profile"]["name"] == "Ascend910_9362"
    assert rows[0]["artifact_refs"]["tap_trace"]["stored"] is True
    assert (tmp_path / "kernelbook" / "online_lessons" / "codex_goal" / "conv").exists()
