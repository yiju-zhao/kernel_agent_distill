import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.lesson_miner import mine_lessons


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
