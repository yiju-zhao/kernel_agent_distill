import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import track_db

def _db(tmp_path):
    return track_db.connect(str(tmp_path / "t.db"))

def test_open_problems_lists_only_open(tmp_path):
    c = _db(tmp_path)
    track_db.upsert_problem(c, "p1", "conv1")
    track_db.upsert_problem(c, "p2", "conv2")
    track_db.mark_solved(c, "p2", 1.5, "code")
    ids = [p["problem_id"] for p in track_db.open_problems(c)]
    assert ids == ["p1"]

def test_apply_verdict_is_idempotent(tmp_path):
    c = _db(tmp_path)
    track_db.create_batch(c, "r0", 0, [{"task_id": "p1#r0", "problem_id": "p1"}])
    v = {"correct": True, "ast_compliant": True, "speedup": 2.0}
    assert track_db.apply_verdict(c, "p1#r0", v) == 1   # applied
    assert track_db.apply_verdict(c, "p1#r0", v) == 0   # no-op second time

def test_apply_verdict_unknown_task_is_noop(tmp_path):
    c = _db(tmp_path)
    assert track_db.apply_verdict(c, "ghost#r0", {"correct": False}) == 0

def test_unverified_and_lost(tmp_path):
    c = _db(tmp_path)
    track_db.create_batch(c, "r0", 0, [
        {"task_id": "p1#r0", "problem_id": "p1"},
        {"task_id": "p2#r0", "problem_id": "p2"}])
    track_db.apply_verdict(c, "p1#r0", {"correct": True, "ast_compliant": True})
    unv = [t["task_id"] for t in track_db.unverified_tasks(c, "r0")]
    assert unv == ["p2#r0"]
    track_db.mark_lost(c, "p2#r0")
    assert [t["status"] for t in track_db.unverified_tasks(c, "r0")] == ["lost"]
