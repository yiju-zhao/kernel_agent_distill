"""Drop-in remote replacement for geak.eval_client.evaluate: runs the kernel on the
remote NPU sandbox via the cross-site HTTPS queue relay. Same evaluate(...) signature
and same return-dict shape as eval_client.parse_response.

GB10 env: RELAY_URL=https://47.76.103.20 (direct, no proxy), RELAY_TOKEN=<token>."""
import os
import re
import sys
import time

_RELAY_DIR = "/home/yubaifeng/e84381970/drkernel-lab/cluster/queue-relay"


def _infra_error_message(exc):
    text = str(exc)
    lowered = text.lower()
    markers = ("remote end closed", "tunnel connection failed", "timed out")
    if any(m in lowered for m in markers) or re.search(r"\b(?:407|403|504)\b", text):
        return text
    return None


def _synthetic_verdict(error_message, infra_failure):
    return {"correct": False, "ast_compliant": None, "speedup": None,
            "compiled": None, "decoy_kernel": None,
            "error_message": error_message, "diff": None,
            "ast_violations": None, "infra_failure": infra_failure}


class RemoteEvalClient:
    def __init__(self, relay=None, code_queue="code_queue", result_queue="result_queue",
                 timeout=1800, poll=2.0, infra_retries=2):
        if relay is None:
            if _RELAY_DIR not in sys.path:
                sys.path.insert(0, _RELAY_DIR)
            from relay_client import Relay
            relay = Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
                          proxy=os.environ.get("https_proxy"))
        self.relay = relay
        self.code_queue = code_queue
        self.result_queue = result_queue
        self.timeout = timeout
        self.poll = poll
        self.infra_retries = infra_retries

    def evaluate(self, reference_code, kernel_code, task_id, entry_point="Model",
                 reference_backend="pytorch"):
        self.relay.enqueue(self.code_queue, {
            "task_id": task_id,
            "reference_code": reference_code,
            "kernel_code": kernel_code,
            "entry_point": entry_point,
            "backend": "triton",
            "reference_backend": reference_backend,
        })
        deadline = time.time() + self.timeout
        infra_errors = 0
        while True:
            try:
                item = self.relay.dequeue(self.result_queue)
            except Exception as e:
                msg = _infra_error_message(e)
                if msg and infra_errors < self.infra_retries:
                    now = time.time()
                    if now >= deadline:
                        return _synthetic_verdict(
                            f"remote eval timed out after {self.timeout}s", True)
                    infra_errors += 1
                    if self.poll:
                        time.sleep(min(self.poll, max(0, deadline - now)))
                    continue
                return _synthetic_verdict(msg or str(e), bool(msg))
            if item is not None:
                if item.get("task_id") == task_id:
                    return item
                try:
                    self.relay.enqueue(self.result_queue, item)  # not ours — put back
                except Exception as e:
                    msg = _infra_error_message(e)
                    return _synthetic_verdict(msg or str(e), bool(msg))
            if time.time() >= deadline:
                return _synthetic_verdict(
                    f"remote eval timed out after {self.timeout}s", True)
            if self.poll:
                time.sleep(self.poll)
