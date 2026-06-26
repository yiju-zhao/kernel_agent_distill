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
