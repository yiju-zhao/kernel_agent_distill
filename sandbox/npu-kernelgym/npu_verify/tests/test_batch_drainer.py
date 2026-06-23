# sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # sandbox/npu-kernelgym
sys.path.insert(0, ROOT)
import npu_batch_drainer as d


class FakeRelay:
    def __init__(self):
        self.q = {}
    def enqueue(self, queue, item):
        self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        items = self.q.get(queue, []); return items.pop(0) if items else None
    def stats(self):
        return {k: len(v) for k, v in self.q.items()}


def _fake_verify(task):
    return {"task_id": task["task_id"], "batch_id": task.get("batch_id"),
            "correct": task["task_id"].startswith("p1"), "ast_compliant": True}


def _seed_batch(r):
    r.enqueue("code_queue", {"task_id": "p1#r0", "batch_id": "r0", "kernel_code": "a"})
    r.enqueue("code_queue", {"task_id": "p2#r0", "batch_id": "r0", "kernel_code": "b"})
    r.enqueue("code_ctrl", {"batch_id": "r0", "count": 2,
                            "task_ids": ["p1#r0", "p2#r0"], "kind": "code"})


def test_idle_when_no_batch(tmp_path):
    r = FakeRelay()
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       inflight_path=str(tmp_path / "inflight.json"))
    assert out["status"] == "idle"
    assert r.stats().get("result_ctrl", 0) == 0


def test_drains_verifies_and_pushes_results(tmp_path):
    r = FakeRelay(); _seed_batch(r)
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       verify_fn=_fake_verify, inflight_path=str(tmp_path / "inflight.json"))
    assert out == {"status": "drained", "count": 2, "discrepancy": None}
    assert [x["task_id"] for x in r.q["result_queue"]] == ["p1#r0", "p2#r0"]
    assert all(x.get("batch_id") == "r0" for x in r.q["result_queue"])
    m = r.q["result_ctrl"][0]
    assert m["count"] == 2 and m["task_ids"] == ["p1#r0", "p2#r0"] and m["kind"] == "result"
    assert r.stats().get("code_queue", 0) == 0      # fully drained
    assert not os.path.exists(str(tmp_path / "inflight.json"))   # cleared


def test_verify_task_preserves_batch_id_through_compaction():
    # The real verify_task runs the verdict through compact_result_item, whose
    # keep_top allowlist drops batch_id. The contract requires it be re-attached.
    item = d.verify_task({"task_id": "p1#r7", "batch_id": "r7"},
                         eval_fn=lambda task: {"compiled": True, "correctness": True})
    assert item["task_id"] == "p1#r7"
    assert item["batch_id"] == "r7"


def test_discrepancy_reported_when_ids_mismatch(tmp_path):
    r = FakeRelay()
    r.enqueue("code_queue", {"task_id": "p1#r0", "batch_id": "r0"})
    r.enqueue("code_ctrl", {"batch_id": "r0", "count": 1,
                            "task_ids": ["pX#r0"], "kind": "code"})  # manifest disagrees
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       verify_fn=_fake_verify, inflight_path=str(tmp_path / "inflight.json"))
    assert out["discrepancy"] is not None
    assert r.q["result_ctrl"][0]["discrepancy"] is not None


def test_resumes_from_inflight_after_crash(tmp_path):
    import json
    inflight = str(tmp_path / "inflight.json")
    with open(inflight, "w") as fh:
        json.dump({"manifest": {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]},
                   "tasks": [{"task_id": "p1#r0", "batch_id": "r0"}]}, fh)
    r = FakeRelay()   # nothing on code_queue — must come from inflight
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       verify_fn=_fake_verify, inflight_path=inflight)
    assert out["status"] == "drained" and out["count"] == 1
    assert r.q["result_queue"][0]["task_id"] == "p1#r0"
    assert not os.path.exists(inflight)
