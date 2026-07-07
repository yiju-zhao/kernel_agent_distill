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
    # Ascend device execution faults (aicore watchdog / abnormal exec, 507014/507015).
    # These are infra noise (device timeout, or the *reference* crashing during timing),
    # NOT a correctness verdict on our kernel — must be retried, never counted as a fail.
    # Checked before compile/runtime/mismatch branches, which would otherwise swallow them.
    if ("wait for compute device to finish failed" in low
            or "the aicore execution" in low
            or "aclrtsynchronizedevicewithtimeout" in low
            or "reference timing failed" in low
            or "507014" in low or "507015" in low):
        return "aicore_device_fault"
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


def feedback_hint(ev):
    """Turn a raw verdict into an ACTIONABLE, cause-oriented hint for the next round.
    The bare 'pass_rate=95.5%' is not actionable — map it to the likely root cause so
    the model fixes the bug instead of resubmitting the same near-miss."""
    cat = ev.get("failure_category") or classify_verdict(ev)
    details = extract_error_details(ev)
    pr = details.get("pass_rate")
    hint = None
    if cat == "output_mismatch" and pr is not None:
        if pr >= 90.0:
            hint = (f"{pr:.1f}% of elements already match, so the error is LOCALIZED — on Ascend this "
                    "is almost always a BOUNDARY/PADDING bug (the output halo ring). Re-check that "
                    "padding lanes are BOTH value-masked (other=0.0) AND address-clamped "
                    "(tl.where(in_bounds, idx, 0)) at the image borders, and that OH/OW are computed correctly.")
        elif pr >= 15.0:
            hint = (f"{pr:.1f}% match — this is the FP16 signature: your tl.dot is running in fp16 (default) "
                    "so ~5e-4 error exceeds the fp32 grader on most elements. FIX: pass "
                    "input_precision='ieee' to tl.dot to force true fp32. If it already has ieee, then "
                    "re-check the (n,oh,ow)/(ic,kh,kw) index decode and padding mask.")
        else:
            hint = (f"Only {pr:.1f}% of elements match — a STRUCTURAL indexing error (wrong "
                    "im2col / GEMM index mapping). Re-derive the (n,oh,ow) and (ic,kh,kw) decode from scratch.")
    elif cat == "ub_overflow":
        hint = "UB overflow: reduce BLOCK sizes and the accumulator footprint; process fewer output cols/channels per program."
    elif cat == "static_decoy":
        hint = ("Rejected as non-pure-Triton (decoy). Implement ALL compute inside @triton.jit; no "
                "torch.*/F.*/tensor-method compute in forward — only allocation/shape/weight plumbing.")
    elif cat == "aicore_device_fault":
        hint = "Device fault/timeout (infra). Your kernel may be too slow — avoid tl.dot with input_precision='ieee'; use a simpler vector FMA."
    base = ev.get("error_message") or ""
    if hint:
        return "HINT: " + hint + ("\n\n" + base if base else "")
    return base


def is_infra_failure(ev):
    return classify_verdict(ev) in {
        "remote_timeout_or_disconnect", "cann_env_runtime", "aicore_device_fault"}
