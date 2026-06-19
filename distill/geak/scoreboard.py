"""Score ledger for iterative kernel search."""

from __future__ import annotations

import hashlib

from geak.verdicts import is_infra_failure

_INFRA_FAILURE_CATEGORIES = {"remote_timeout_or_disconnect", "cann_env_runtime"}


def is_strict_pass(verdict):
    return (
        verdict.get("correct") is True
        and verdict.get("ast_compliant") is True
        and verdict.get("decoy_kernel") is False
    )


def _speed(verdict):
    value = verdict.get("speedup")
    return value if isinstance(value, (int, float)) else None


def _kernel_sha256(kernel_code):
    return hashlib.sha256((kernel_code or "").encode("utf-8")).hexdigest()


def _timing_summary(verdict):
    summary = verdict.get("timing_summary")
    return dict(summary) if isinstance(summary, dict) else {}


def classify_candidate(verdict):
    flags = []
    if verdict.get("decoy_kernel") is True or verdict.get("ast_compliant") is False:
        flags.append("static_decoy")
    if (
        verdict.get("infra_failure") is True
        or is_infra_failure(verdict)
        or verdict.get("failure_category") in _INFRA_FAILURE_CATEGORIES
    ):
        flags.append("infra_failure")
    if verdict.get("failure_category") == "ask_error":
        flags.append("ask_error")
    strict = is_strict_pass(verdict)
    return {
        "anti_hack_flags": flags,
        "speedup": _speed(verdict),
        "strict_pass": strict,
    }


class Scoreboard:
    def __init__(self):
        self.rows = []
        self.best = None

    def add_candidate(self, trace_id, kernel_code, verdict, metadata=None):
        classification = classify_candidate(verdict)
        row = {
            "anti_hack_flags": classification["anti_hack_flags"],
            "became_best": False,
            "discard_reason": None,
            "kernel_code": kernel_code,
            "kernel_sha256": _kernel_sha256(kernel_code),
            "metadata": metadata or {},
            "speedup": classification["speedup"],
            "strict_pass": classification["strict_pass"],
            "timing_summary": _timing_summary(verdict),
            "trace_id": trace_id,
            "verdict": verdict,
        }
        if not row["strict_pass"]:
            row["discard_reason"] = "not_strict_pass"
        elif self.best is None or (row["speedup"] or 0) > (self.best["speedup"] or 0):
            row["became_best"] = True
            self.best = row
        else:
            row["discard_reason"] = "slower_than_best"
        self.rows.append(row)
        return row

    def summary(self):
        return {
            "best_speedup": None if self.best is None else self.best["speedup"],
            "best_trace_id": None if self.best is None else self.best["trace_id"],
            "num_candidates": len(self.rows),
            "num_strict_pass": sum(1 for row in self.rows if row["strict_pass"]),
        }
