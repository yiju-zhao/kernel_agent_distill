"""Thin client for the :10908 new-standard KernelGYM /evaluate."""
import json, os, urllib.request
KERNELGYM_URL = os.environ.get("KERNELGYM_URL", "http://127.0.0.1:10908")

def build_request(ref, kernel, task_id, entry_point="Model", reference_backend="pytorch"):
    return {
        "task_id": task_id, "reference_code": ref, "kernel_code": kernel,
        "entry_point": entry_point, "backend": "triton",
        "reference_backend": reference_backend, "workflow": "kernelbench",
    }

def parse_response(raw: dict) -> dict:
    decoy = raw.get("decoy_kernel")
    return {
        "correct": bool(raw.get("correctness")),
        "ast_compliant": (not decoy) if decoy is not None else None,
        "speedup": raw.get("speedup"),
        "compiled": raw.get("compiled"),
        "decoy_kernel": decoy,
        "error_message": raw.get("error_message"),
        "diff": raw.get("diff") or (raw.get("metadata") or {}).get("diff"),
        "ast_violations": raw.get("ast_violations") or (raw.get("metadata") or {}).get("ast_violations"),
        "raw": raw,
    }

def evaluate(ref, kernel, task_id, entry_point="Model", reference_backend="pytorch", timeout=600):
    req = build_request(ref, kernel, task_id, entry_point, reference_backend)
    r = urllib.request.Request(f"{KERNELGYM_URL}/evaluate", data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return parse_response(json.loads(resp.read()))
