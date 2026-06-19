import json
import os
import sys

import pytest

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


def test_trace_recorder_stores_empty_raw_events_when_provided(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_empty_raw",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    trace_id = recorder.record_round(
        problem={"name": "empty_raw", "reference_code": "class Model: pass"},
        round_info={"idx": 0, "phase": "correct"},
        context={},
        candidate={"kernel_code": "class ModelNew: pass"},
        verdict={"correct": False},
        raw_events="",
    )

    run_root = tmp_path / "run_empty_raw"
    rounds = [json.loads(line) for line in (run_root / "rounds.jsonl").read_text().splitlines()]
    raw_event_ref = rounds[0]["raw_event_ref"]
    raw_event_path = run_root / "artifacts" / "raw_events_restricted" / f"{trace_id}.jsonl"
    assert raw_event_ref["stored"] is True
    assert raw_event_ref["path"] == f"artifacts/raw_events_restricted/{trace_id}.jsonl"
    assert raw_event_ref["training_export_allowed"] is False
    assert raw_event_path.read_text() == ""


def test_trace_recorder_record_round_initializes_manifest_for_fresh_run(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_rounds",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=2,
        sandbox={"backend": "mock"},
    )

    for idx in range(2):
        recorder.record_round(
            problem={"name": "rounds", "reference_code": "class Model: pass"},
            round_info={"idx": idx, "phase": "correct"},
            context={},
            candidate={"kernel_code": "class ModelNew: pass"},
            verdict={"correct": False},
        )

    run_root = tmp_path / "run_rounds"
    assert (run_root / "manifest.json").exists()
    rounds = [json.loads(line) for line in (run_root / "rounds.jsonl").read_text().splitlines()]
    assert len(rounds) == 2


def test_trace_recorder_rejects_colliding_run_ids(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run/a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    colliding_recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )

    with pytest.raises(ValueError, match="run id collision"):
        colliding_recorder.write_manifest()


def test_trace_recorder_rejects_colliding_run_id_before_round_write(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run/a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    colliding_recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )

    with pytest.raises(ValueError, match="run id collision"):
        colliding_recorder.record_round(
            problem={"name": "collision", "reference_code": "class Model: pass"},
            round_info={"idx": 0, "phase": "correct"},
            context={},
            candidate={"kernel_code": "class ModelNew: pass"},
            verdict={"correct": False},
        )

    assert not (tmp_path / "run_a" / "rounds.jsonl").exists()


def test_trace_recorder_manifest_write_is_idempotent_for_same_provenance(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
        baseline_skill_version="triton_ascend@v3",
    )
    recorder.write_manifest()

    same_recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
        baseline_skill_version="triton_ascend@v3",
    )
    same_recorder.write_manifest()


def test_trace_recorder_rejects_manifest_mismatch_on_write(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    changed_recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v5",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )

    with pytest.raises(ValueError, match="manifest mismatch"):
        changed_recorder.write_manifest()


def test_trace_recorder_rejects_non_empty_run_dir_without_manifest(tmp_path):
    run_root = tmp_path / "run_a"
    run_root.mkdir()
    (run_root / "orphan.txt").write_text("orphan")

    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )

    with pytest.raises(ValueError, match="missing manifest"):
        recorder.write_manifest()


def test_trace_recorder_rejects_manifest_mismatch_before_round_write(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    changed_recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v5",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )

    with pytest.raises(ValueError, match="manifest mismatch"):
        changed_recorder.record_round(
            problem={"name": "mismatch", "reference_code": "class Model: pass"},
            round_info={"idx": 0, "phase": "correct"},
            context={},
            candidate={"kernel_code": "class ModelNew: pass"},
            verdict={"correct": False},
        )


def test_trace_recorder_preserves_external_skill_refs_in_context(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_external_refs",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.record_round(
        problem={"name": "p1", "reference_code": "class Model: pass"},
        round_info={"idx": 0, "phase": "repair"},
        context={
            "external_skill_refs": [
                {
                    "source_name": "ascendopgenagent_triton",
                    "source_commit": "abc",
                    "source_path": "kernel-verifier/SKILL.md",
                    "kernelbook_path": "external_refs/ascendopgenagent_triton/abc/kernel-verifier/SKILL.md",
                    "query": "role=verifier failure=static_decoy",
                    "reason": "phase=repair failure=static_decoy",
                }
            ]
        },
        candidate={"kernel_code": "class ModelNew: pass"},
        verdict={"correct": False, "failure_category": "static_decoy"},
    )

    rows = [
        json.loads(line)
        for line in (tmp_path / "run_external_refs" / "rounds.jsonl").read_text().splitlines()
    ]
    assert rows[0]["context"]["external_skill_refs"][0]["source_path"] == "kernel-verifier/SKILL.md"


def test_trace_recorder_archives_tap_trace_and_native_skill_manifest(tmp_path):
    tap = tmp_path / "tap.jsonl"
    tap.write_text('{"event":"teacher request"}\n')
    manifest = {
        "enabled_skills": ["kernel-generator"],
        "runtime": "claude-code",
        "source_commit": "abc",
        "source_name": "ascendopgenagent_triton",
    }
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_tap_refs",
        teacher_backend="claude-code",
        skill_version="native",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )

    recorder.record_round(
        problem={"name": "p1", "reference_code": "class Model: pass"},
        round_info={"idx": 0, "phase": "native_skill"},
        context={"native_skill_manifest": manifest},
        candidate={"kernel_code": "class ModelNew: pass"},
        verdict={"correct": True, "ast_compliant": True, "decoy_kernel": False},
        tap_trace_path=tap,
    )

    rows = [
        json.loads(line)
        for line in (tmp_path / "run_tap_refs" / "rounds.jsonl").read_text().splitlines()
    ]
    tap_ref = rows[0]["artifact_refs"]["tap_trace"]
    assert rows[0]["context"]["native_skill_manifest"] == manifest
    assert tap_ref["stored"] is True
    assert tap_ref["training_export_allowed"] is False
    assert (tmp_path / "run_tap_refs" / tap_ref["path"] / "tap.jsonl").exists()
