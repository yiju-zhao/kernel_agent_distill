"""Classify eval verdicts and extract compact error details for feedback."""
import re


def _error(ev):
    return str(ev.get("error_message") or "")


def classify_verdict(ev):
    err = _error(ev)
    low = err.lower()
    if ev.get("decoy_kernel") or ev.get("ast_compliant") is False:
        return "static_decoy"
    if ev.get("correct") and not ev.get("decoy_kernel") and ev.get("ast_compliant") is not False:
        return "pass"
    if (("remote" in low and ("timed out" in low or "timeout" in low or "closed" in low))
            or "tunnel connection failed" in low):
        return "remote_timeout_or_disconnect"
    if "no module named 'tbe'" in low or "geinitialize failed" in low or "aclsetcompileopt" in low:
        return "cann_env_runtime"
    if "grid should be less than 65536" in low:
        return "grid_limit"
    if "ub overflow" in low:
        return "ub_overflow"
    if "output mismatch" in low or (ev.get("correct") is False and ev.get("diff")):
        return "output_mismatch"
    if ev.get("compiled") is False:
        return "compile_error"
    if "traceback" in low:
        return "runtime_error"
    if ev.get("correct") is False:
        return "correctness_fail"
    return "unknown"


def _search(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def extract_error_details(ev):
    err = _error(ev)
    details = {}
    pass_rate = _search(r"pass_rate=([0-9.]+)%", err)
    if pass_rate is not None:
        details["pass_rate"] = float(pass_rate)
    failed = _search(r"failed_close_count=([0-9]+/[0-9]+)", err)
    if failed:
        details["failed_close_count"] = failed
    max_abs = _search(r"max_abs_err=([0-9.eE+-]+)", err)
    if max_abs:
        details["max_abs_err"] = max_abs
    mean_abs = _search(r"mean_abs_err=([0-9.eE+-]+)", err)
    if mean_abs:
        details["mean_abs_err"] = mean_abs
    diff = ev.get("diff") or {}
    for key in ("max_abs_err", "n_mismatch", "frac_mismatch", "first_bad_index"):
        if key in diff:
            details[key] = diff[key]
    return details


def is_infra_failure(ev):
    return classify_verdict(ev) in {"remote_timeout_or_disconnect", "cann_env_runtime"}
