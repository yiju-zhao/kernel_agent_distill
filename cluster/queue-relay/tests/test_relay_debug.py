import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import relay_debug as rd


class FakeRelay:
    """In-memory relay: queues are name -> list (FIFO)."""
    def __init__(self, queues=None):
        self.queues = {k: list(v) for k, v in (queues or {}).items()}
        self.enqueued = []

    def enqueue(self, q, item):
        self.queues.setdefault(q, []).append(item)
        self.enqueued.append((q, item))

    def dequeue(self, q, wait=0):
        lst = self.queues.get(q) or []
        return lst.pop(0) if lst else None


def test_qname():
    assert rd._qname("debug_q", "") == "debug_q"
    assert rd._qname("debug_q", "S1") == "debug_q:S1"


def test_poll_matches_req_id():
    relay = FakeRelay({"debug_resp": [{"req_id": "X", "ok": True}]})
    out = rd.poll_for_response(relay, "debug_resp", "X", deadline=100, now=lambda: 0)
    assert out["req_id"] == "X"


def test_poll_skips_stale():
    relay = FakeRelay({"debug_resp": [{"req_id": "OLD"}, {"req_id": "X", "ok": True}]})
    out = rd.poll_for_response(relay, "debug_resp", "X", deadline=100, now=lambda: 0)
    assert out["req_id"] == "X"


def test_poll_times_out():
    relay = FakeRelay({"debug_resp": []})
    ticks = iter([0, 50, 200])
    out = rd.poll_for_response(relay, "debug_resp", "X", deadline=100,
                              now=lambda: next(ticks))
    assert out is None


def test_request_diag_round_trip():
    relay = FakeRelay({"debug_resp:S1": [{"req_id": "FIXED", "diag": "config", "ok": True}]})
    out = rd.request_diag(relay, "config", server_id="S1", wait=120,
                          gen_req_id=lambda: "FIXED", now=lambda: 0)
    assert out["req_id"] == "FIXED"
    # request landed on the server-namespaced code queue
    assert relay.enqueued[0][0] == "debug_q:S1"
    assert relay.enqueued[0][1]["diag"] == "config"
