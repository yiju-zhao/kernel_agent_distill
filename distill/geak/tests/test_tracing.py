import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.tracing import TraceRecorder, safe_component, sha256_text


def test_sha256_text_is_stable():
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_safe_component_removes_path_separators():
    assert safe_component("../1093 Conv2d!") == "1093_Conv2d"


def test_trace_recorder_writes_manifest_round_and_artifacts(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=2,
        sandbox={"backend": "mock", "verifier_version": None},
    )
    recorder.write_manifest()
    trace_id = recorder.record_round(
        problem={
            "name": "1093",
            "reference_code": "class Model: pass",
            "op_signature": ["conv2d"],
        },
        round_info={"idx": 0, "phase": "correct", "goal": "initial"},
        context={"static_snippets": ["template:conv2d"], "tool_queries": [], "files_read": []},
        candidate={"kernel_code": "class ModelNew: pass", "edit_summary": "initial candidate"},
        verdict={"correct": False, "failure_category": "output_mismatch"},
        prompt_text="prompt",
        response_text="response",
        raw_events='{"type":"reasoning"}\n',
        decision_summary={"hypothesis": "shape bug", "actual_fix": "", "outcome": "failed"},
    )

    run_root = tmp_path / "run_a"
    manifest = json.loads((run_root / "manifest.json").read_text())
    assert manifest["run_id"] == "run_a"
    rounds = [json.loads(line) for line in (run_root / "rounds.jsonl").read_text().splitlines()]
    assert len(rounds) == 1
    assert rounds[0]["trace_id"] == trace_id
    assert rounds[0]["problem"]["reference_sha256"] == sha256_text("class Model: pass")
    assert rounds[0]["candidate"]["kernel_sha256"] == sha256_text("class ModelNew: pass")
    assert rounds[0]["raw_event_ref"]["stored"] is True
    assert rounds[0]["raw_event_ref"]["training_export_allowed"] is False
    assert (run_root / "artifacts" / "prompts" / f"{trace_id}.txt").read_text() == "prompt"
    assert (run_root / "artifacts" / "responses" / f"{trace_id}.txt").read_text() == "response"
    assert (run_root / "artifacts" / "raw_events_restricted" / f"{trace_id}.jsonl").exists()
