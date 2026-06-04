"""Load the Opus Stage-0 all100 sweep into tidy pandas frames."""
import glob
import json
import os
import re

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_HERE, "..", "results", "all100")
TRANSCRIPTS = os.path.join(RESULTS_DIR, "transcripts")

# Order matters: most-specific patterns first (ConvTranspose3d before Conv3d).
CATEGORY_PATTERNS = ["ConvTranspose3d", "ConvTranspose2d", "Conv3d", "Conv2d",
                     "BMM", "Matmul", "Gemm"]


def categorize(name: str) -> str:
    for pat in CATEGORY_PATTERNS:
        if re.search(pat, name, re.I):
            return pat
    return "Other"


def _winning_round(t: dict) -> dict:
    """The rounds entry where the kernel became correct (best.round), else the last."""
    best = t.get("best") or {}
    br = best.get("round")
    rounds = t.get("rounds") or []
    if br is not None:
        for r in rounds:
            if r.get("round") == br:
                return r
    return rounds[-1] if rounds else {}


def _kernel_metrics(code: str) -> dict:
    code = code or ""
    return {
        "n_triton_jit": code.count("@triton.jit"),
        "uses_tl_dot": "tl.dot" in code,
        "uses_reduction": any(k in code for k in
                              ("tl.sum", "tl.max", "tl.min", "tl.argmax", "tl.argmin")),
        "kernel_loc": (code.count("\n") + 1) if code else 0,
    }


def load(transcripts_dir: str = TRANSCRIPTS):
    prob_rows, round_rows = [], []
    for f in sorted(glob.glob(os.path.join(transcripts_dir, "*.json"))):
        with open(f) as fh:
            t = json.load(fh)
        name = t["name"]
        best = t.get("best") or {}
        rounds = t.get("rounds") or []
        win = _winning_round(t)
        r0_eval = (rounds[0].get("eval") or {}) if rounds else {}
        km = _kernel_metrics(win.get("kernel_code"))
        prob_rows.append({
            "name": name,
            "problem_id": t.get("problem_id"),
            "category": categorize(name),
            "op_count": len(name.split("_")) - 1,
            "correct": bool(best.get("correct")),
            "final_speedup": best.get("speedup"),
            "decoy": bool((win.get("eval") or {}).get("decoy_kernel")),
            "n_rounds": t.get("n_rounds"),
            "best_round": best.get("round") if best.get("round") is not None else -1,
            "round0_correct": bool(r0_eval.get("correctness")),
            "feedback_fixed": bool(best.get("correct")) and (best.get("round") or 0) > 0,
            **km,
        })
        for r in rounds:
            ev = r.get("eval") or {}
            round_rows.append({
                "name": name,
                "category": categorize(name),
                "round": r.get("round"),
                "compiled": bool(ev.get("compiled")),
                "correctness": bool(ev.get("correctness")),
                "decoy_kernel": bool(ev.get("decoy_kernel")),
                "speedup": ev.get("speedup"),
            })
    return pd.DataFrame(prob_rows), pd.DataFrame(round_rows)
