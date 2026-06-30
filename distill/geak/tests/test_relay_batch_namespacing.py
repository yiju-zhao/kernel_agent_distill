import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from geak import relay_batch, track_db


class FakeRelay:
    def __init__(self): self.q = {}
    def enqueue(self, queue, item): self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        v = self.q.get(queue, []); return v.pop(0) if v else None
    def stats(self): return {k: len(v) for k, v in self.q.items()}


def test_q_helper():
    assert relay_batch.q("code_queue", "") == "code_queue"
    assert relay_batch.q("code_queue", "gb10a") == "code_queue:gb10a"


def test_validate_host_id():
    assert relay_batch.validate_host_id("") == ""
    assert relay_batch.validate_host_id("gb10a") == "gb10a"
    for bad in ("a:b", "x" * 65, "bad host", "a/b"):
        with pytest.raises(ValueError):
            relay_batch.validate_host_id(bad)


def test_commit_batch_namespaced_targets_only_host_queues(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1", "kernel_code": "a"}]
    track_db.create_batch(c, "r0", 0, tasks)
    relay_batch.commit_batch(r, c, "r0", 0, tasks, host_id="gb10a")
    assert r.q["code_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert "code_ctrl:gb10a" in r.q
    assert "code_queue" not in r.q and "code_ctrl" not in r.q   # bare untouched


def test_results_ready_and_drain_namespaced():
    r = FakeRelay()
    r.enqueue("result_queue:gb10a", {"task_id": "p1#r0"})
    r.enqueue("result_ctrl:gb10a", {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]})
    assert relay_batch.results_ready(r, host_id="gb10a") is True
    assert relay_batch.results_ready(r, host_id="gb10b") is False   # isolated
    out = relay_batch.drain_results(r, host_id="gb10a")
    assert [x["task_id"] for x in out["results"]] == ["p1#r0"]


def test_bare_fallback_unchanged(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1"}]
    track_db.create_batch(c, "r0", 0, tasks)
    relay_batch.commit_batch(r, c, "r0", 0, tasks)        # no host_id
    assert "code_queue" in r.q and "code_ctrl" in r.q     # bare names


def test_validate_server_id():
    assert relay_batch.validate_server_id("") == ""
    assert relay_batch.validate_server_id("S1") == "S1"
    for bad in ("a:b", "x" * 65, "bad srv", "a/b"):
        with pytest.raises(ValueError):
            relay_batch.validate_server_id(bad)


def test_code_q_three_cases():
    assert relay_batch.code_q("code_queue", "", "") == "code_queue"
    assert relay_batch.code_q("code_queue", "", "gb10a") == "code_queue:gb10a"
    assert relay_batch.code_q("code_queue", "S1", "gb10a") == "code_queue:S1:gb10a"


def test_commit_batch_server_addressed_targets_two_segment_code(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1", "kernel_code": "a"}]
    track_db.create_batch(c, "r0", 0, tasks)
    relay_batch.commit_batch(r, c, "r0", 0, tasks, host_id="gb10a", server_id="S1")
    assert r.q["code_queue:S1:gb10a"][0]["task_id"] == "p1#r0"
    assert r.q["code_ctrl:S1:gb10a"][0]["host_id"] == "gb10a"
    assert r.q["code_ctrl:S1:gb10a"][0]["server_id"] == "S1"
    assert "code_queue:gb10a" not in r.q          # not the legacy one-segment name


def test_commit_batch_rejects_server_without_host(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1"}]
    track_db.create_batch(c, "r0", 0, tasks)
    with pytest.raises(ValueError):
        relay_batch.commit_batch(r, c, "r0", 0, tasks, host_id="", server_id="S1")


def test_reset_relay_batch_server_addressed_drains_two_segment_channel():
    r = FakeRelay()
    r.enqueue("code_queue:S1:gb10a", {"task_id": "p1#r0"})
    r.enqueue("code_ctrl:S1:gb10a", {"batch_id": "r0", "count": 1})
    r.enqueue("code_queue:gb10a", {"task_id": "other"})        # legacy channel — must be untouched
    drained = relay_batch.reset_relay_batch(r, host_id="gb10a", server_id="S1")
    assert drained == 2
    assert not r.q.get("code_queue:S1:gb10a")                  # S1's channel emptied
    assert not r.q.get("code_ctrl:S1:gb10a")
    assert r.q["code_queue:gb10a"] == [{"task_id": "other"}]   # legacy one-segment untouched
