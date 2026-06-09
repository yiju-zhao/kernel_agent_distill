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
