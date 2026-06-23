import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import relay_batch, track_db


class FakeRelay:
    def __init__(self):
        self.q = {}
    def enqueue(self, queue, item):
        self.q.setdefault(queue, []).append(item)
        return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        items = self.q.get(queue, [])
        return items.pop(0) if items else None
    def stats(self):
        return {k: len(v) for k, v in self.q.items()}


def _tasks():
    return [{"task_id": "p1#r0", "problem_id": "p1", "kernel_code": "a"},
            {"task_id": "p2#r0", "problem_id": "p2", "kernel_code": "b"}]


def test_commit_writes_tasks_then_manifest_last(tmp_path):
    r = FakeRelay()
    c = track_db.connect(str(tmp_path / "t.db"))
    tasks = _tasks()
    track_db.create_batch(c, "r0", 0, tasks)
    m = relay_batch.commit_batch(r, c, "r0", 0, tasks)
    assert [t["task_id"] for t in r.q["code_queue"]] == ["p1#r0", "p2#r0"]
    assert m == r.q["code_ctrl"][0]
    assert m["count"] == 2 and m["task_ids"] == ["p1#r0", "p2#r0"] and m["kind"] == "code"
    # DB side effects: all enqueued + batch committed
    assert all(t["enqueued"] == 1 for t in c.execute("SELECT enqueued FROM tasks"))
    assert c.execute("SELECT status FROM batches WHERE batch_id='r0'").fetchone()[0] == "committed"


def test_results_ready_and_drain():
    r = FakeRelay()
    # simulate CN having pushed 2 results then the manifest last
    r.enqueue("result_queue", {"task_id": "p1#r0", "correct": True})
    r.enqueue("result_queue", {"task_id": "p2#r0", "correct": False})
    r.enqueue("result_ctrl", {"batch_id": "r0", "count": 2,
                              "task_ids": ["p1#r0", "p2#r0"], "kind": "result",
                              "discrepancy": None})
    assert relay_batch.results_ready(r) is True
    out = relay_batch.drain_results(r)
    assert out["manifest"]["count"] == 2
    assert [x["task_id"] for x in out["results"]] == ["p1#r0", "p2#r0"]
    assert relay_batch.results_ready(r) is False  # manifest consumed


def test_drain_results_none_when_no_manifest():
    assert relay_batch.drain_results(FakeRelay()) is None


def test_reset_drains_code_side():
    r = FakeRelay()
    r.enqueue("code_queue", {"task_id": "p1#r0"})
    r.enqueue("code_ctrl", {"batch_id": "r0"})
    assert relay_batch.reset_relay_batch(r) == 2
    assert r.stats().get("code_queue", 0) == 0 and r.stats().get("code_ctrl", 0) == 0
