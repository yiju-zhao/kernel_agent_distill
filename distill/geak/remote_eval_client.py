"""Drop-in remote replacement for geak.eval_client.evaluate: runs the kernel on the
remote NPU sandbox via the cross-site HTTPS queue relay. Same evaluate(...) signature
and same return-dict shape as eval_client.parse_response.

Protocol: the CN verifier runs the round-based **BSP batch drainer** (it only drains
a channel when a `code_ctrl` manifest is present). Since the teacher harness evaluates
one candidate at a time, each evaluate() ships a **count=1 batch**: it enqueues the
task to code_queue, then a code_ctrl manifest (LAST, the readiness flag), and collects
the verdict from result_queue (draining the result_ctrl manifest so nothing orphans).

GB10 env: RELAY_URL=https://47.76.103.20 (direct, no proxy), RELAY_TOKEN=<token>.
host_id/server_id namespace the queues exactly like the batch pipeline (default = bare
single-host/single-server)."""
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
    def __init__(self, relay=None, host_id="", server_id="",
                 timeout=1800, poll=2.0, infra_retries=2):
        if relay is None:
            if _RELAY_DIR not in sys.path:
                sys.path.insert(0, _RELAY_DIR)
            from relay_client import Relay
            relay = Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
                          proxy=os.environ.get("https_proxy"))
        self.relay = relay
        self.host_id = host_id
        self.server_id = server_id
        # BSP queue names, namespaced like the batch pipeline (single source of truth).
        from geak.relay_batch import (code_q, q, CODE_QUEUE, CODE_CTRL,
                                       RESULT_QUEUE, RESULT_CTRL)
        self.code_queue = code_q(CODE_QUEUE, server_id, host_id)
        self.code_ctrl = code_q(CODE_CTRL, server_id, host_id)
        self.result_queue = q(RESULT_QUEUE, host_id)
        self.result_ctrl = q(RESULT_CTRL, host_id)
        self.timeout = timeout
        self.poll = poll
        self.infra_retries = infra_retries

    def _drain_result_ctrl(self):
        """Best-effort cleanup of this batch's result manifest (we already have the
        verdict, so an infra error here must not fail the eval)."""
        try:
            self.relay.dequeue(self.result_ctrl)
        except Exception:
            pass

    def evaluate(self, reference_code, kernel_code, task_id, entry_point="Model",
                 reference_backend="pytorch"):
        batch_id = task_id  # unique per eval -> one count=1 batch
        # Commit a single-task BSP batch: task first, then the manifest LAST (its
        # presence is what makes the CN drainer pick the batch up).
        payload = {
            "task_id": task_id,
            "batch_id": batch_id,
            "reference_code": reference_code,
            "kernel_code": kernel_code,
            "entry_point": entry_point,
            "backend": "triton",
            "reference_backend": reference_backend,
        }
        # Optional eval-shape overrides ride the payload; the CN drainer forwards them to
        # /evaluate. Lets the slow conv set cut perf trials / raise the sandbox per-task
        # timeout so correct-but-slow kernels aren't killed by the 300s cap.
        for env_key, field in (("NPU_NUM_PERF", "num_perf_trials"),
                               ("NPU_NUM_CORRECT", "num_correct_trials"),
                               ("NPU_TASK_TIMEOUT", "timeout")):
            val = os.environ.get(env_key)
            if val:
                try:
                    payload[field] = int(val)
                except ValueError:
                    pass
        self.relay.enqueue(self.code_queue, payload)
        self.relay.enqueue(self.code_ctrl, {
            "batch_id": batch_id, "round": 0, "count": 1, "task_ids": [task_id],
            "kind": "code", "host_id": self.host_id, "server_id": self.server_id,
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
                    self._drain_result_ctrl()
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
