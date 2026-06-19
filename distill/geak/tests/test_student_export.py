import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.student_export import export_static_sft


def _write_rounds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _strict_pass_row(reference_code_ref="artifacts/references/ref.py", kernel_ref="artifacts/kernels/k.py"):
    return {
        "trace_id": "t1",
        "problem": {"name": "p1", "reference_code_ref": reference_code_ref},
        "round": {"idx": 0, "phase": "correct"},
        "context": {"static_snippets": ["template:conv2d"]},
        "candidate": {"kernel_ref": kernel_ref, "kernel_sha256": "abc"},
        "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.1},
        "raw_event_ref": {"stored": True, "path": "artifacts/raw_events_restricted/t1.jsonl", "contains_cot": True},
    }


def test_export_static_sft_excludes_raw_cot(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [_strict_pass_row()])
    (tmp_path / "artifacts" / "references").mkdir(parents=True)
    (tmp_path / "artifacts" / "kernels").mkdir(parents=True)
    (tmp_path / "artifacts" / "references" / "ref.py").write_text("class Model: pass")
    (tmp_path / "artifacts" / "kernels" / "k.py").write_text("class ModelNew: pass")
    out = tmp_path / "sft.jsonl"
    count = export_static_sft(rounds, out)
    assert count == 1
    sample = json.loads(out.read_text())
    assert sample["source_trace_id"] == "t1"
    assert "class Model: pass" in sample["messages"][1]["content"]
    assert sample["messages"][2]["content"] == "class ModelNew: pass"
    assert "raw_events_restricted" not in json.dumps(sample)
    assert sample["label_quality"]["raw_cot_excluded"] is True


def test_export_static_sft_builds_repair_sample_from_previous_failure(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "trace_id": "t-prev",
            "problem": {"name": "p1", "reference_code_ref": "artifacts/references/ref.py"},
            "round": {"idx": 0, "phase": "correct"},
            "context": {"static_snippets": ["template:conv2d"]},
            "candidate": {"kernel_ref": "artifacts/kernels/prev.py", "kernel_sha256": "prev"},
            "verdict": {
                "correct": False,
                "ast_compliant": True,
                "decoy_kernel": False,
                "failure_category": "output_mismatch",
            },
            "feedback_text": "fix padding",
        },
        {
            "trace_id": "t-fixed",
            "problem": {"name": "p1", "reference_code_ref": "artifacts/references/ref.py"},
            "round": {"idx": 1, "phase": "correct"},
            "context": {"static_snippets": ["template:conv2d"]},
            "candidate": {"kernel_ref": "artifacts/kernels/fixed.py", "kernel_sha256": "fixed"},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.1},
        },
    ])
    (tmp_path / "artifacts" / "references").mkdir(parents=True)
    (tmp_path / "artifacts" / "kernels").mkdir(parents=True)
    (tmp_path / "artifacts" / "references" / "ref.py").write_text("class Model: pass")
    (tmp_path / "artifacts" / "kernels" / "prev.py").write_text("class BrokenModelNew: pass")
    (tmp_path / "artifacts" / "kernels" / "fixed.py").write_text("class FixedModelNew: pass")
    out = tmp_path / "sft.jsonl"

    count = export_static_sft(rounds, out)

    assert count == 1
    sample = json.loads(out.read_text())
    assert sample["view"] == "repair_sft"
    user_content = sample["messages"][1]["content"]
    assert "class BrokenModelNew: pass" in user_content
    assert "fix padding" in user_content
    assert "output_mismatch" in user_content
    assert sample["messages"][2]["content"] == "class FixedModelNew: pass"


def test_export_static_sft_rejects_absolute_reference_ref(tmp_path):
    outside_ref = tmp_path / "outside_ref.py"
    outside_ref.write_text("raw outside reference")
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [_strict_pass_row(reference_code_ref=str(outside_ref))])
    (tmp_path / "artifacts" / "kernels").mkdir(parents=True)
    (tmp_path / "artifacts" / "kernels" / "k.py").write_text("class ModelNew: pass")

    with pytest.raises(ValueError):
        export_static_sft(rounds, tmp_path / "sft.jsonl")


def test_export_static_sft_rejects_kernel_ref_traversal(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [_strict_pass_row(kernel_ref="artifacts/kernels/../raw_events_restricted/t1.jsonl")])
    (tmp_path / "artifacts" / "references").mkdir(parents=True)
    (tmp_path / "artifacts" / "kernels").mkdir(parents=True)
    (tmp_path / "artifacts" / "raw_events_restricted").mkdir(parents=True)
    (tmp_path / "artifacts" / "references" / "ref.py").write_text("class Model: pass")
    (tmp_path / "artifacts" / "raw_events_restricted" / "t1.jsonl").write_text("secret cot")

    with pytest.raises(ValueError):
        export_static_sft(rounds, tmp_path / "sft.jsonl")


def test_export_static_sft_rejects_restricted_reference_ref_without_exporting_raw_content(tmp_path):
    raw_content = "secret chain of thought"
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [_strict_pass_row(reference_code_ref="artifacts/raw_events_restricted/t1.jsonl")])
    (tmp_path / "artifacts" / "raw_events_restricted").mkdir(parents=True)
    (tmp_path / "artifacts" / "kernels").mkdir(parents=True)
    (tmp_path / "artifacts" / "raw_events_restricted" / "t1.jsonl").write_text(raw_content)
    (tmp_path / "artifacts" / "kernels" / "k.py").write_text("class ModelNew: pass")
    out = tmp_path / "sft.jsonl"

    with pytest.raises(ValueError):
        export_static_sft(rounds, out)

    if out.exists():
        assert raw_content not in out.read_text()
