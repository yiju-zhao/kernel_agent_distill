#!/usr/bin/env python3
"""Evaluate a kernel against KernelGYM, mirroring the training reward client.

The /evaluate endpoint runs the full workflow synchronously and returns the
EvaluationResponse directly (no polling needed). The payload mirrors
drkernel/kernel/rewards/reward_client.py:635 so this probe sees exactly what
training sees.

Conventions (verified in kernelgym/workflow/kernelbench.py):
  - entry_point="Model"  -> reference must contain `class Model`
  - kernel must contain `class ModelNew`  (entry_point + "New")
  - reference_backend="pytorch" is required to time the baseline -> speedup
"""
import json
import urllib.request

KERNELGYM_URL = "http://127.0.0.1:10907"


def evaluate(reference_code: str, kernel_code: str, *, task_id: str,
             entry_point: str = "Model", detect_decoy_kernel: bool = True,
             num_correct_trials: int = 5, num_perf_trials: int = 100,
             timeout: int = 300, client_timeout: int = 600) -> dict:
    payload = {
        "task_id": task_id,
        "reference_code": reference_code,
        "kernel_code": kernel_code,
        "backend": "triton",
        "reference_backend": "pytorch",
        "entry_point": entry_point,
        "workflow": "kernelbench",
        "num_correct_trials": num_correct_trials,
        "num_perf_trials": num_perf_trials,
        "timeout": timeout,
        "priority": "normal",
        "is_valid": False,
        "use_reference_cache": False,
        "verbose_errors": True,
        "enable_profiling": False,
        "detect_decoy_kernel": detect_decoy_kernel,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{KERNELGYM_URL}/evaluate", data=data,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=client_timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    return {
        "status": result.get("status"),
        "compiled": result.get("compiled"),
        "correctness": result.get("correctness"),
        "decoy_kernel": result.get("decoy_kernel"),
        "speedup": result.get("speedup"),
        "reference_runtime": result.get("reference_runtime"),
        "kernel_runtime": result.get("kernel_runtime"),
        "error_message": result.get("error_message"),
        "error_code": result.get("error_code"),
    }


def health() -> dict:
    with urllib.request.urlopen(f"{KERNELGYM_URL}/health", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    # Gate A: KernelGYM plumbing sanity, 0 Opus cost.
    # Build an identity ModelNew (subclass of the reference Model) and confirm the
    # pipeline returns correctness=True with speedup ~1.0. detect_decoy_kernel=False
    # because an identity module has no real Triton kernel (would be flagged decoy).
    import os
    print("[gateA] health:", json.dumps(health().get("status"), default=str))
    problems_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "problems", "problems_sample.jsonl")
    with open(problems_path) as f:
        prob = json.loads(f.readline())
    ref = prob["reference_code"]
    identity_kernel = ref + "\n\nclass ModelNew(Model):\n    pass\n"
    print(f"[gateA] evaluating identity ModelNew for: {prob['name']}")
    out = evaluate(ref, identity_kernel, task_id="gateA_identity",
                   detect_decoy_kernel=False, client_timeout=600)
    print("[gateA] result:", json.dumps(out, indent=2, default=str))
