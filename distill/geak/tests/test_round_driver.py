# distill/geak/tests/test_round_driver.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "sandbox", "npu-kernelgym"))
from geak import round_driver as rd, track_db


class FakeRelay:
    def __init__(self):
        self.q = {}
    def enqueue(self, queue, item):
        self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        items = self.q.get(queue, []); return items.pop(0) if items else None
    def stats(self):
        return {k: len(v) for k, v in self.q.items()}


def _prob(pid):
    return {"problem_id": pid, "name": pid, "reference_code": "ref",
            "entry_point": "Model", "prompt_text": "make a kernel"}


def _ctx(tmp_path, ask_fn, problems):
    db = track_db.connect(str(tmp_path / "t.db"))
    return {"db": db, "relay": FakeRelay(),
            "problems": {p["problem_id"]: p for p in problems},
            "ask_fn": ask_fn, "retrieve_fn": lambda *a: [],
            "system": "sys", "goal": "correct", "state_dir": str(tmp_path / "state")}


def test_task_id_scheme():
    assert rd.task_id_for("p1", 3) == "p1#r3"
    assert rd.task_id_for("p1", 3, retry=1) == "p1#r3.1"


def test_one_round_marks_solved(tmp_path):
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    out = rd.generate_and_commit_round(ctx, 0)
    assert out["batch_id"] == "r0" and out["manifest"]["count"] == 1
    # CN verifies p1 as a strict pass
    import npu_batch_drainer as d
    d.drain_once(ctx["relay"], pending_dir=str(tmp_path / "p"),
                 verify_fn=lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                                      "correct": True, "ast_compliant": True, "speedup": 2.0},
                 inflight_path=str(tmp_path / "ig.json"))
    res = rd.collect_and_apply_round(ctx, 0, "r0")
    assert res["verified"] == 1 and res["lost"] == []
    assert [p["problem_id"] for p in track_db.open_problems(ctx["db"])] == []   # solved

def test_full_run_stops_when_all_solved(tmp_path):
    # round 0: p1 fails, p2 passes; round 1: p1 passes -> all solved in 2 rounds
    def ask(m):
        return ("```python\nclass ModelNew: pass\n```", None)
    ctx = _ctx(tmp_path, ask_fn=ask, problems=[_prob("p1"), _prob("p2")])

    def verdict_for(tid):
        pid, _, rnd = tid.partition("#")
        if pid == "p2":
            return {"correct": True, "ast_compliant": True, "speedup": 1.2}
        return {"correct": rnd == "r1", "ast_compliant": True, "speedup": 1.0}

    import npu_batch_drainer as d
    # drive 2 rounds manually, simulating CN between commit and collect
    for k in range(2):
        out = rd.generate_and_commit_round(ctx, k)
        if out["batch_id"]:
            d.drain_once(ctx["relay"], pending_dir=str(tmp_path / f"p{k}"),
                         verify_fn=lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                                              **verdict_for(t["task_id"])},
                         inflight_path=str(tmp_path / f"ig{k}.json"))
            rd.collect_and_apply_round(ctx, k, out["batch_id"])
    assert [p["problem_id"] for p in track_db.open_problems(ctx["db"])] == []

def test_lost_task_marked_when_no_result(tmp_path):
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    rd.generate_and_commit_round(ctx, 0)
    # CN never runs -> no result manifest; collect with timeout=0 marks the task lost
    res = rd.collect_and_apply_round(ctx, 0, "r0", round_timeout=0.0)
    assert res["lost"] == ["p1#r0"]


def test_orphan_results_from_prior_round_do_not_desync(tmp_path):
    import npu_batch_drainer as d
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    relay = ctx["relay"]
    # Simulate a flap that left round-0 orphans on the relay, p1 still open in the DB.
    track_db.upsert_problem(ctx["db"], "p1", "p1", None)
    relay.enqueue("result_queue", {"task_id": "p1#r0", "batch_id": "r0",
                                   "correct": True, "ast_compliant": True, "speedup": 9.0})
    relay.enqueue("result_ctrl", {"batch_id": "r0", "count": 1,
                                  "task_ids": ["p1#r0"], "kind": "result", "discrepancy": None})
    # Round 1 runs normally: generate+commit, CN verifies p1#r1 (speedup 1.0), then collect.
    out = rd.generate_and_commit_round(ctx, 1)
    assert out["batch_id"] == "r1"
    d.drain_once(relay, pending_dir=str(tmp_path / "p"),
                 verify_fn=lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                                      "correct": True, "ast_compliant": True, "speedup": 1.0},
                 inflight_path=str(tmp_path / "ig.json"))
    res = rd.collect_and_apply_round(ctx, 1, "r1")
    assert res["verified"] == 1
    assert res["lost"] == []
    assert "p1#r0" in res["discrepancy"]          # orphan drained + discarded, not applied
    row = ctx["db"].execute(
        "SELECT status, best_speedup FROM problems WHERE problem_id='p1'").fetchone()
    assert row[0] == "solved"
    assert row[1] == 1.0                           # round-1 verdict won, NOT the orphan's 9.0


def test_round_driver_uses_host_namespaced_queues(tmp_path):
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    ctx["host_id"] = "gb10a"
    out = rd.generate_and_commit_round(ctx, 0)
    assert out["batch_id"] == "r0"
    relay = ctx["relay"]
    assert "code_queue:gb10a" in relay.q and "code_ctrl:gb10a" in relay.q
    assert "code_queue" not in relay.q          # nothing on the bare channel


def test_generate_and_commit_round_uses_server_id(tmp_path):
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("pa")])
    ctx["host_id"] = "gb10a"
    ctx["server_id"] = "S1"
    out = rd.generate_and_commit_round(ctx, 0)
    assert out["batch_id"] == "r0"
    relay = ctx["relay"]
    assert "code_queue:S1:gb10a" in relay.q       # server-addressed code channel
    assert "code_ctrl:S1:gb10a" in relay.q
    assert "code_queue:gb10a" not in relay.q      # not the legacy one-segment name


def test_run_round_batch_seeds_problems_on_fresh_db(tmp_path):
    # Regression: run_round_batch must register problems BEFORE the open-problems
    # guard. Before the fix, a fresh DB had no open problems, so the loop broke on
    # round 0 (rounds=0) and nothing was ever generated or committed.
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    # round_timeout=0 / poll=0 -> collect returns at once (no CN); the problem stays
    # open. We only assert the round actually RAN and the problem got registered.
    summary = rd.run_round_batch(ctx, max_rounds=1, round_timeout=0.0, poll=0)
    assert ctx["db"].execute("SELECT COUNT(*) FROM problems").fetchone()[0] == 1
    assert summary["rounds"] == 1               # was 0 before the fix
    assert ctx["db"].execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1  # a batch was committed
