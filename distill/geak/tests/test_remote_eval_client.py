import geak.remote_eval_client as remote_eval_client
from geak.remote_eval_client import RemoteEvalClient


class FakeRelay:
    def __init__(self, scripted_results):
        self.code = []
        self.results = list(scripted_results)

    def enqueue(self, q, item):
        (self.code if q == "code_queue" else self.results).append(item)

    def dequeue(self, q):
        if q == "result_queue" and self.results:
            return self.results.pop(0)
        return None


def test_returns_matching_verdict():
    verdict = {"correct": True, "ast_compliant": True, "speedup": 1.5, "compiled": True,
               "decoy_kernel": False, "error_message": None, "diff": None,
               "ast_violations": None, "task_id": "p_c0_abc"}
    rec = RemoteEvalClient(relay=FakeRelay([verdict]), poll=0)
    out = rec.evaluate("ref", "kernel", "p_c0_abc", "Model")
    assert out["correct"] is True and out["speedup"] == 1.5
    assert rec.relay.code[0]["task_id"] == "p_c0_abc"
    assert rec.relay.code[0]["backend"] == "triton"


def test_requeues_other_task_then_matches():
    other = {"task_id": "OTHER", "correct": False}
    mine = {"task_id": "MINE", "correct": True, "compiled": True}
    rec = RemoteEvalClient(relay=FakeRelay([other, mine]), poll=0)
    out = rec.evaluate("r", "k", "MINE", "Model")
    assert out["correct"] is True and out["task_id"] == "MINE"


def test_timeout_returns_synthetic_verdict():
    rec = RemoteEvalClient(relay=FakeRelay([]), timeout=0, poll=0)
    out = rec.evaluate("r", "k", "NOPE", "Model")
    assert out["compiled"] is None
    assert "timed out" in out["error_message"]


class FlakyRelay(FakeRelay):
    def __init__(self):
        super().__init__([{"task_id": "MINE", "correct": True, "compiled": True, "ast_compliant": True}])
        self.dequeue_calls = 0

    def dequeue(self, q):
        self.dequeue_calls += 1
        if self.dequeue_calls == 1:
            raise ConnectionError("Remote end closed connection without response")
        return super().dequeue(q)


class AlwaysInfraRelay(FakeRelay):
    def __init__(self):
        super().__init__([])
        self.dequeue_calls = 0

    def dequeue(self, q):
        self.dequeue_calls += 1
        raise ConnectionError("Remote end closed connection without response")


def test_retries_transient_dequeue_error_without_new_code_enqueue():
    relay = FlakyRelay()
    rec = RemoteEvalClient(relay=relay, timeout=2, poll=0, infra_retries=1)
    out = rec.evaluate("ref", "kernel", "MINE", "Model")
    assert out["correct"] is True
    assert len(relay.code) == 1
    assert relay.dequeue_calls == 2


def test_timeout_verdict_marks_infra_failure():
    rec = RemoteEvalClient(relay=FakeRelay([]), timeout=0, poll=0, infra_retries=0)
    out = rec.evaluate("r", "k", "NOPE", "Model")
    assert out["compiled"] is None
    assert out["infra_failure"] is True


def test_exhausted_infra_retry_returns_infra_failure_verdict():
    relay = AlwaysInfraRelay()
    rec = RemoteEvalClient(relay=relay, timeout=2, poll=0, infra_retries=1)
    out = rec.evaluate("ref", "kernel", "MINE", "Model")
    assert relay.dequeue_calls == 2
    assert len(relay.code) == 1
    assert set(out) == {
        "correct", "ast_compliant", "speedup", "compiled", "decoy_kernel",
        "error_message", "diff", "ast_violations", "infra_failure",
    }
    assert out["correct"] is False
    assert out["infra_failure"] is True


def test_retry_sleep_is_bounded_by_remaining_timeout(monkeypatch):
    relay = AlwaysInfraRelay()
    sleeps = []
    times = iter([100.0, 100.25])

    def fake_time():
        return next(times, 100.25)

    monkeypatch.setattr(remote_eval_client.time, "time", fake_time)
    monkeypatch.setattr(remote_eval_client.time, "sleep", sleeps.append)

    rec = RemoteEvalClient(relay=relay, timeout=1, poll=5, infra_retries=1)
    out = rec.evaluate("ref", "kernel", "MINE", "Model")
    assert out["infra_failure"] is True
    assert sleeps == [0.75]


def test_requeue_infra_error_returns_infra_failure_verdict():
    class RequeueFailsRelay(FakeRelay):
        def enqueue(self, q, item):
            if q == "result_queue":
                raise ConnectionError("Tunnel connection failed")
            super().enqueue(q, item)

    relay = RequeueFailsRelay([{"task_id": "OTHER", "correct": False}])
    rec = RemoteEvalClient(relay=relay, timeout=2, poll=0, infra_retries=0)
    out = rec.evaluate("ref", "kernel", "MINE", "Model")
    assert len(relay.code) == 1
    assert out["correct"] is False
    assert out["infra_failure"] is True
