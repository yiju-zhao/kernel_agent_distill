import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import relay_debug_responder as rdr


class FakeRelay:
    def __init__(self, stats=None):
        self._stats = stats or {}
    def stats(self):
        return dict(self._stats)
    def health(self):
        return {"ok": True}


def _ctx(**kw):
    base = dict(relay=FakeRelay(), server_id="S1", repo="/repo", here="/repo/sandbox",
                sandbox_url="http://localhost:6999", drainer_log="/no/such/log",
                token="secrettoken", relay_url="https://r", relay_env_path="/x/.relay.env")
    base.update(kw)
    return rdr.Ctx(**base)


def test_unknown_diag():
    res = rdr.run_diag("nope", _ctx())
    assert res["ok"] is False and "unknown" in res["error"]


def test_config_shape_no_plaintext_token():
    res = rdr.run_diag("config", _ctx())
    assert res["ok"] is True
    out = res["output"]
    assert out["server_id"] == "S1"
    assert out["token_fp"] != "secrettoken"     # fingerprint, not plaintext
    assert len(out["token_fp"]) == 12


def test_diag_exception_is_caught():
    def boom(argv, timeout=15):
        raise RuntimeError("git missing")
    res = rdr.run_diag("gitrev", _ctx(run_cmd=boom))
    assert res["ok"] is False and "git missing" in res["error"]


def test_drain_dryrun_uses_injected_discovery():
    relay = FakeRelay(stats={"code_ctrl:S1:h1": 1, "code_queue:S1:h1": 3})
    ctx = _ctx(relay=relay,
               discover_hosts=lambda r, sid: ["h1"],
               code_q=lambda base, sid, h: f"{base}:{sid}:{h}")
    res = rdr.run_diag("drain-dryrun", ctx)
    assert res["ok"] is True
    plan = res["output"]["plan"][0]
    assert plan["code_queue"] == "code_queue:S1:h1"
    assert plan["code_queue_depth"] == 3
    assert plan["code_ctrl_depth"] == 1


def test_handle_request_wraps_metadata():
    resp = rdr.handle_request({"req_id": "R1", "diag": "config"}, _ctx())
    assert resp["req_id"] == "R1"
    assert resp["server_id"] == "S1"
    assert resp["diag"] == "config"
    assert resp["ok"] is True
    assert isinstance(resp["ts"], float)


class FakeRelayQ:
    """FIFO relay with enqueue+dequeue for the serve-loop test."""
    def __init__(self, queues=None):
        self.queues = {k: list(v) for k, v in (queues or {}).items()}
    def stats(self):
        return {k: len(v) for k, v in self.queues.items()}
    def health(self):
        return {"ok": True}
    def enqueue(self, q, item):
        self.queues.setdefault(q, []).append(item)
    def dequeue(self, q, wait=0):
        lst = self.queues.get(q) or []
        return lst.pop(0) if lst else None


def test_serve_one_cycle_routes_response():
    relay = FakeRelayQ({"debug_q:S1": [{"req_id": "R9", "diag": "config"}]})
    ctx = _ctx(relay=relay)
    ticks = iter([0, 0, 999])      # iter1 serves, iter2 empty, iter3 past deadline
    served = rdr.serve(relay, ctx, deadline=100, dequeue_wait=1,
                       now=lambda: next(ticks))
    assert served == 1
    resp = relay.queues["debug_resp:S1"][0]
    assert resp["req_id"] == "R9" and resp["server_id"] == "S1" and resp["ok"] is True


def test_serve_survives_transient_dequeue_error():
    class FlakyRelay(FakeRelayQ):
        def __init__(self, queues=None):
            super().__init__(queues)
            self.calls = 0
        def dequeue(self, q, wait=0):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("proxy 504")
            return super().dequeue(q, wait=wait)
    relay = FlakyRelay({"debug_q:S1": [{"req_id": "R1", "diag": "config"}]})
    ctx = _ctx(relay=relay)
    ticks = iter([0, 0, 0, 999])   # error tick, serve tick, empty tick, exit
    served = rdr.serve(relay, ctx, deadline=100, dequeue_wait=1,
                       now=lambda: next(ticks), sleep=lambda s: None)
    assert served == 1
    assert relay.queues["debug_resp:S1"][0]["req_id"] == "R1"
