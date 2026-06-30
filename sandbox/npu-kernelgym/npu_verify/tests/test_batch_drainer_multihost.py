# sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # sandbox/npu-kernelgym
REPO = os.path.dirname(os.path.dirname(ROOT))          # repo root
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(REPO, "distill"))      # for the headline test's round_driver import
import npu_batch_drainer as d


class FakeRelay:
    def __init__(self): self.q = {}
    def enqueue(self, queue, item): self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        v = self.q.get(queue, []); return v.pop(0) if v else None
    def stats(self): return {k: len(v) for k, v in self.q.items()}


def _seed_host(r, host):
    r.enqueue(f"code_queue:{host}", {"task_id": f"p1#r0", "batch_id": "r0"})
    r.enqueue(f"code_ctrl:{host}", {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]})


def _fake_verify(task):
    return {"task_id": task["task_id"], "batch_id": task.get("batch_id"),
            "correct": True, "ast_compliant": True}


def test_discover_pending_hosts():
    r = FakeRelay(); _seed_host(r, "gb10a"); _seed_host(r, "gb10b")
    r.enqueue("code_ctrl", {"x": 1})           # a legacy bare batch too
    assert d.discover_pending_hosts(r) == ["", "gb10a", "gb10b"]


def test_discover_pending_hosts_ignores_malformed():
    r = FakeRelay()
    r.enqueue("code_ctrl:gb10a", {"x": 1})
    r.enqueue("code_ctrl:bad:name", {"x": 1})   # extra colon -> invalid host_id
    r.enqueue("code_ctrl:weird!", {"x": 1})     # bad char -> invalid host_id
    assert d.discover_pending_hosts(r) == ["gb10a"]


def test_drain_all_routes_each_host_to_its_own_result_channel(tmp_path):
    r = FakeRelay(); _seed_host(r, "gb10a"); _seed_host(r, "gb10b")
    out = d.drain_all(r, pending_dir=str(tmp_path / "p"), verify_fn=_fake_verify)
    assert r.q["result_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert r.q["result_queue:gb10b"][0]["task_id"] == "p1#r0"
    assert "result_ctrl:gb10a" in r.q and "result_ctrl:gb10b" in r.q
    assert "result_queue" not in r.q           # no cross-channel leakage
    assert out["gb10a"]["status"] == "drained" and out["gb10b"]["status"] == "drained"


def test_drain_host_once_resumes_per_host_inflight(tmp_path):
    import json
    inflight = str(tmp_path / ".npu_drainer_inflight.gb10a.json")
    with open(inflight, "w") as fh:
        json.dump({"manifest": {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]},
                   "tasks": [{"task_id": "p1#r0", "batch_id": "r0"}]}, fh)
    r = FakeRelay()    # nothing on the relay — must come from inflight
    out = d.drain_host_once(r, "gb10a", pending_dir=str(tmp_path / "p"),
                            verify_fn=_fake_verify, inflight_path=inflight)
    assert out["status"] == "drained" and out["host"] == "gb10a"
    assert r.q["result_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert not os.path.exists(inflight)


def test_headline_two_hosts_no_cross_pickup(tmp_path):
    """Hosts A and B commit over one relay; drain_all serves both; each host's
    collect applies ONLY its own verdict. Distinct problems per host (pa vs pb)
    give distinct task_ids, so a broken shared-channel impl would mis-route and
    fail (A would see pb#r0, not in its expected set -> pa#r0 lost)."""
    from geak import round_driver as rd, track_db

    relay = FakeRelay()

    def _ctx(host, prob_id):
        db = track_db.connect(str(tmp_path / f"{host}.db"))
        return {"db": db, "relay": relay, "problems": {prob_id: {
                    "problem_id": prob_id, "name": prob_id, "reference_code": "ref",
                    "entry_point": "Model", "prompt_text": "go"}},
                "ask_fn": lambda m: ("```python\nclass ModelNew: pass\n```", None),
                "retrieve_fn": lambda *a: [], "system": "s", "goal": "correct",
                "state_dir": str(tmp_path / f"state_{host}"), "host_id": host}

    ca = _ctx("gb10a", "pa")
    cb = _ctx("gb10b", "pb")
    rd.generate_and_commit_round(ca, 0)
    rd.generate_and_commit_round(cb, 0)
    # one CN pass verifies both hosts' batches
    d.drain_all(relay, pending_dir=str(tmp_path / "p"),
                verify_fn=lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                                     "correct": True, "ast_compliant": True, "speedup": 1.0})
    ra = rd.collect_and_apply_round(ca, 0, "r0")
    rb = rd.collect_and_apply_round(cb, 0, "r0")
    assert ra["verified"] == 1 and ra["lost"] == []
    assert rb["verified"] == 1 and rb["lost"] == []
    assert track_db.open_problems(ca["db"]) == []   # A solved its own problem (pa)
    assert track_db.open_problems(cb["db"]) == []   # B solved its own problem (pb)


def _seed_server_host(r, server, host):
    r.enqueue(f"code_queue:{server}:{host}", {"task_id": "p1#r0", "batch_id": "r0"})
    r.enqueue(f"code_ctrl:{server}:{host}", {"batch_id": "r0", "count": 1,
                                             "task_ids": ["p1#r0"], "host_id": host,
                                             "server_id": server})


def test_discover_pending_hosts_scoped_to_server():
    r = FakeRelay()
    _seed_server_host(r, "S1", "gb10a")
    _seed_server_host(r, "S1", "gb10b")
    _seed_server_host(r, "S2", "gb10c")
    _seed_host(r, "legacy")                 # one-segment, belongs to server ""
    assert d.discover_pending_hosts(r, "S1") == ["gb10a", "gb10b"]
    assert d.discover_pending_hosts(r, "S2") == ["gb10c"]
    assert d.discover_pending_hosts(r, "") == ["legacy"]   # legacy ignores two-segment


def test_code_q_and_inflight_path():
    assert d._code_q("code_queue", "", "") == "code_queue"
    assert d._code_q("code_queue", "", "gb10a") == "code_queue:gb10a"
    assert d._code_q("code_queue", "S1", "gb10a") == "code_queue:S1:gb10a"
    p = d._inflight_path("S1", "gb10a")
    assert p.endswith(".npu_drainer_inflight.S1.gb10a.json")
    p0 = d._inflight_path("", "")
    assert p0.endswith(".npu_drainer_inflight.default.default.json")


def test_drain_all_for_server_routes_home_by_host(tmp_path):
    r = FakeRelay()
    _seed_server_host(r, "S1", "gb10a")
    _seed_server_host(r, "S1", "gb10b")
    _seed_server_host(r, "S2", "gb10c")     # another server's work — must be untouched
    out = d.drain_all(r, server_id="S1", pending_dir=str(tmp_path / "p"),
                      verify_fn=_fake_verify)
    assert r.q["result_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert r.q["result_queue:gb10b"][0]["task_id"] == "p1#r0"
    assert r.q["result_queue:gb10a"][0]["server_id"] == "S1"     # provenance tag
    assert "result_queue:gb10c" not in r.q                       # S2's host not served
    assert r.q.get("code_ctrl:S2:gb10c")                         # S2's batch still queued
    assert out["gb10a"]["status"] == "drained" and out["gb10b"]["status"] == "drained"


def test_drain_host_once_none_manifest_is_idle(tmp_path):
    """Stats says pending but the manifest is already gone (duplicate server_id race):
    bail as idle, do not crash on manifest['count']."""
    class StaleRelay(FakeRelay):
        def stats(self):                     # claims a batch exists...
            return {"code_ctrl:S1:gb10a": 1}
        def dequeue(self, queue, wait=0):    # ...but the manifest is already gone
            return None
    out = d.drain_host_once(StaleRelay(), "gb10a", "S1",
                            pending_dir=str(tmp_path / "p"),
                            inflight_path=str(tmp_path / "if.json"),
                            verify_fn=_fake_verify)
    assert out["status"] == "idle"


def test_headline_two_servers_no_cross_pickup(tmp_path):
    """Hosts a,b address S1; host c addresses S2. Each server's drain serves only
    its hosts; each host's collect applies only its own verdict."""
    from geak import round_driver as rd, track_db

    relay = FakeRelay()

    def _ctx(host, server, prob_id):
        db = track_db.connect(str(tmp_path / f"{host}.db"))
        return {"db": db, "relay": relay, "problems": {prob_id: {
                    "problem_id": prob_id, "name": prob_id, "reference_code": "ref",
                    "entry_point": "Model", "prompt_text": "go"}},
                "ask_fn": lambda m: ("```python\nclass ModelNew: pass\n```", None),
                "retrieve_fn": lambda *a: [], "system": "s", "goal": "correct",
                "state_dir": str(tmp_path / f"state_{host}"),
                "host_id": host, "server_id": server}

    ca = _ctx("gb10a", "S1", "pa")
    cb = _ctx("gb10b", "S1", "pb")
    cc = _ctx("gb10c", "S2", "pc")
    rd.generate_and_commit_round(ca, 0)
    rd.generate_and_commit_round(cb, 0)
    rd.generate_and_commit_round(cc, 0)
    vf = lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                    "correct": True, "ast_compliant": True, "speedup": 1.0}
    d.drain_all(relay, server_id="S1", pending_dir=str(tmp_path / "p1"), verify_fn=vf)
    d.drain_all(relay, server_id="S2", pending_dir=str(tmp_path / "p2"), verify_fn=vf)
    ra = rd.collect_and_apply_round(ca, 0, "r0")
    rb = rd.collect_and_apply_round(cb, 0, "r0")
    rc_ = rd.collect_and_apply_round(cc, 0, "r0")
    assert ra["verified"] == 1 and ra["lost"] == []
    assert rb["verified"] == 1 and rb["lost"] == []
    assert rc_["verified"] == 1 and rc_["lost"] == []
    assert track_db.open_problems(ca["db"]) == []
    assert track_db.open_problems(cb["db"]) == []
    assert track_db.open_problems(cc["db"]) == []
