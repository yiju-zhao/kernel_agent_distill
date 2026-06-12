"""Map an NPU KernelGYM /evaluate EvaluationResult into the GEAK verdict dict
(same shape as drkernel-lab/distill/geak/eval_client.parse_response), so the GB10
reflector consumes NPU verdicts unchanged."""
from typing import Any, Dict, Optional


def _f(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def map_evaluation_result(ev: Dict[str, Any]) -> Dict[str, Any]:
    md = ev.get("metadata") or {}
    compiled = ev.get("compiled")
    correct = ev.get("correctness")
    decoy = ev.get("decoy_kernel")

    if compiled is False:
        error_message = (md.get("compilation_error") or ev.get("error_message")
                         or "Kernel compilation failed")
    elif correct is False:
        error_message = (md.get("correctness_detail") or md.get("runtime_error")
                         or md.get("correctness_issue") or ev.get("error_message")
                         or "Kernel produced incorrect results")
    else:
        error_message = ev.get("error_message")

    diff = None
    maxd = md.get("max_difference")
    if isinstance(maxd, list) and maxd:
        v = _f(maxd[-1])
        diff = {"max_abs_err": v} if v is not None else None
    elif maxd is not None:
        v = _f(maxd)
        diff = {"max_abs_err": v} if v is not None else None

    return {
        "correct": bool(correct) if correct is not None else None,
        "ast_compliant": (not decoy) if decoy is not None else None,
        "speedup": _f(ev.get("speedup")),
        "compiled": bool(compiled) if compiled is not None else None,
        "decoy_kernel": decoy,
        "error_message": error_message,
        "diff": diff,
        "ast_violations": None,
        "raw": ev,
    }
