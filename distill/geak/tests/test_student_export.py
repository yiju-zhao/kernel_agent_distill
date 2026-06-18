import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.student_export import export_static_sft


def _write_rounds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_export_static_sft_excludes_raw_cot(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [{
        "trace_id": "t1",
        "problem": {"name": "p1", "reference_code_ref": "artifacts/references/ref.py"},
        "round": {"idx": 0, "phase": "correct"},
        "context": {"static_snippets": ["template:conv2d"]},
        "candidate": {"kernel_ref": "artifacts/kernels/k.py", "kernel_sha256": "abc"},
        "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.1},
        "raw_event_ref": {"stored": True, "path": "artifacts/raw_events_restricted/t1.jsonl", "contains_cot": True},
    }])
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
