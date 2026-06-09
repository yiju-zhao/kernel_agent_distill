import npu_verify_worker as w


class FakeRelay:
    def __init__(self):
        self.results = []

    def enqueue(self, q, item):
        self.results.append((q, item))

    def dequeue(self, q):
        return None


def test_process_one_maps_and_enqueues():
    relay = FakeRelay()
    task = {"task_id": "T1", "reference_code": "r", "kernel_code": "k", "entry_point": "Model"}
    fake_eval = lambda t: {"compiled": True, "correctness": True, "decoy_kernel": False,
                           "speedup": 1.7, "metadata": {}}
    w.process_one(relay, task, eval_on_sandbox=fake_eval)
    q, item = relay.results[0]
    assert q == "result_queue"
    assert item["task_id"] == "T1" and item["correct"] is True and item["speedup"] == 1.7


def test_process_one_sandbox_error_still_enqueues_failure():
    relay = FakeRelay()

    def boom(t):
        raise RuntimeError("npu OOM")

    w.process_one(relay, {"task_id": "T2"}, eval_on_sandbox=boom)
    q, item = relay.results[0]
    assert item["task_id"] == "T2" and item["compiled"] is False
    assert "npu OOM" in item["error_message"]
