import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.lesson_miner import mine_lessons, write_lessons


def _write_rounds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_mine_lessons_finds_failed_to_fixed_transition(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "trace_id": "a",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 0},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
            "candidate": {"kernel_sha256": "old"},
        },
        {
            "trace_id": "b",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 1},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.2},
            "candidate": {"kernel_sha256": "new"},
            "decision_summary": {"actual_fix": "Fixed stride divisibility check."},
        },
    ])
    lessons = mine_lessons(rounds)
    assert len(lessons) == 1
    assert lessons[0]["scope"]["ops"] == ["convtranspose2d"]
    assert lessons[0]["scope"]["failures"] == ["output_mismatch"]
    assert lessons[0]["evidence"]["positive_traces"][0]["before"] == "a"
    assert lessons[0]["evidence"]["positive_traces"][0]["after"] == "b"


def test_mine_lessons_skips_remote_timeout_before_strict_pass(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "trace_id": "a",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 0},
            "verdict": {
                "correct": False,
                "failure_category": "remote_timeout_or_disconnect",
                "error_message": "remote eval timed out",
            },
            "candidate": {"kernel_sha256": "old"},
        },
        {
            "trace_id": "b",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 1},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.2},
            "candidate": {"kernel_sha256": "new"},
        },
    ])

    assert mine_lessons(rounds) == []


def test_mine_lessons_skips_ask_error_before_strict_pass(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "trace_id": "a",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 0},
            "verdict": {"correct": False, "failure_category": "ask_error"},
            "candidate": {"kernel_sha256": "old"},
        },
        {
            "trace_id": "b",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 1},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.2},
            "candidate": {"kernel_sha256": "new"},
        },
    ])

    assert mine_lessons(rounds) == []


def test_mine_lessons_skips_pairs_with_missing_problem_name(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "trace_id": "a",
            "problem": {"op_signature": ["convtranspose2d"]},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
            "candidate": {"kernel_sha256": "old"},
        },
        {
            "trace_id": "b",
            "problem": {"op_signature": ["convtranspose2d"]},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
            "candidate": {"kernel_sha256": "new"},
        },
    ])
    assert mine_lessons(rounds) == []


def test_mine_lessons_skips_pairs_with_missing_trace_id(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
            "candidate": {"kernel_sha256": "old"},
        },
        {
            "trace_id": "b",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
            "candidate": {"kernel_sha256": "new"},
        },
    ])
    assert mine_lessons(rounds) == []


def test_write_lessons_keeps_unsafe_trace_ids_directly_under_out_dir(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "trace_id": "../a",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
            "candidate": {"kernel_sha256": "old"},
        },
        {
            "trace_id": "b/c",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
            "candidate": {"kernel_sha256": "new"},
        },
    ])
    lessons = mine_lessons(rounds)
    assert len(lessons) == 1

    out_dir = tmp_path / "lessons"
    paths = write_lessons(lessons, out_dir)

    assert len(paths) == 1
    assert paths[0].parent == out_dir
    assert paths[0].suffix == ".json"
    assert paths[0].is_file()


def test_write_lessons_rejects_duplicate_output_paths(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        write_lessons([{"id": "same"}, {"id": "same"}], tmp_path / "lessons")


def test_mine_lessons_carries_external_refs_from_successful_repair(tmp_path):
    rounds = [
        {
            "trace_id": "before",
            "problem": {"name": "p1", "op_signature": ["conv2d"]},
            "candidate": {"kernel_sha256": "bad"},
            "context": {
                "external_skill_refs": [
                    {
                        "source_name": "ascendopgenagent_triton",
                        "source_commit": "abc",
                        "source_path": "kernel-verifier/SKILL.md",
                    }
                ]
            },
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
        },
        {
            "trace_id": "after",
            "problem": {"name": "p1", "op_signature": ["conv2d"]},
            "candidate": {"kernel_sha256": "good"},
            "context": {
                "external_skill_refs": [
                    {
                        "source_name": "ascendopgenagent_triton",
                        "source_commit": "abc",
                        "source_path": "kernel-generator/SKILL.md",
                    }
                ]
            },
            "decision_summary": {"actual_fix": "fixed padding mask"},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
        },
    ]
    path = tmp_path / "rounds.jsonl"
    with path.open("w") as f:
        for row in rounds:
            f.write(json.dumps(row) + "\n")

    lessons = mine_lessons(path)

    external_refs = lessons[0]["evidence"]["external_refs"]
    assert external_refs == [
        "ascendopgenagent_triton@abc/kernel-generator/SKILL.md",
        "ascendopgenagent_triton@abc/kernel-verifier/SKILL.md",
    ]
    assert lessons[0]["status"] == "pending_ablation"


def test_mine_lessons_carries_native_skill_and_tap_trace_evidence(tmp_path):
    manifest = {
        "enabled_skills": ["kernel-generator", "kernel-verifier"],
        "runtime": "claude-code",
        "source_commit": "abc",
        "source_name": "ascendopgenagent_triton",
    }
    rounds = [
        {
            "trace_id": "before",
            "problem": {"name": "p1", "op_signature": ["matmul"]},
            "candidate": {"kernel_sha256": "bad"},
            "context": {"native_skill_manifest": manifest},
            "artifact_refs": {"tap_trace": {"path": "artifacts/raw_events_restricted/claude_tap/before"}},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
        },
        {
            "trace_id": "after",
            "problem": {"name": "p1", "op_signature": ["matmul"]},
            "candidate": {"kernel_sha256": "good"},
            "context": {"native_skill_manifest": manifest},
            "artifact_refs": {"tap_trace": {"path": "artifacts/raw_events_restricted/claude_tap/after"}},
            "decision_summary": {"actual_fix": "fixed tile mask"},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
        },
    ]
    path = tmp_path / "rounds.jsonl"
    _write_rounds(path, rounds)

    lessons = mine_lessons(path)

    evidence = lessons[0]["evidence"]
    assert evidence["native_skill_manifests"] == [manifest]
    assert evidence["tap_trace_refs"] == [
        "artifacts/raw_events_restricted/claude_tap/after",
        "artifacts/raw_events_restricted/claude_tap/before",
    ]
