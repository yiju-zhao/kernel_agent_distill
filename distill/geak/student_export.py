"""Export static SFT samples from GEAK trace rounds."""

from __future__ import annotations

import json
from pathlib import Path


def _read_jsonl(path):
    rows = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_artifact(run_root, rel):
    if not rel:
        return ""
    return (Path(run_root) / rel).read_text()


def _strict_pass(row):
    verdict = row.get("verdict") or {}
    return (
        verdict.get("correct") is True
        and verdict.get("ast_compliant") is True
        and verdict.get("decoy_kernel") is False
    )


def _view_name(row):
    round_info = row.get("round") or {}
    if round_info.get("idx") == 0:
        return "initial_sft"
    return "repair_sft"


def _sample_id(row, view):
    trace_id = row.get("trace_id") or "unknown_trace"
    round_idx = (row.get("round") or {}).get("idx")
    return f"{trace_id}:{view}:{round_idx}"


def _user_content(reference_code, selected_context, verifier_feedback):
    return "\n\n".join([
        "Reference code:\n" + reference_code,
        "Selected context JSON:\n" + json.dumps(selected_context, sort_keys=True),
        "Verifier feedback JSON:\n" + json.dumps(verifier_feedback, sort_keys=True),
    ])


def _build_sample(run_root, row):
    problem = row.get("problem") or {}
    context = row.get("context") or {}
    candidate = row.get("candidate") or {}
    verdict = row.get("verdict") or {}
    view = _view_name(row)
    reference_code = _read_artifact(run_root, problem.get("reference_code_ref"))
    kernel_code = _read_artifact(run_root, candidate.get("kernel_ref"))
    selected_context = {
        "context": context,
        "problem": {
            "name": problem.get("name"),
            "op_signature": problem.get("op_signature", []),
        },
    }
    verifier_feedback = {
        "decision_summary": row.get("decision_summary") or {},
        "feedback_text": row.get("feedback_text"),
        "preflight": row.get("preflight"),
        "verdict": verdict,
    }

    return {
        "label_quality": {
            "ast_compliant": verdict.get("ast_compliant") is True,
            "correct": verdict.get("correct") is True,
            "decoy_kernel": verdict.get("decoy_kernel") is True,
            "raw_cot_excluded": True,
            "strict_pass": _strict_pass(row),
        },
        "messages": [
            {
                "content": "You are optimizing a PyTorch model by writing a replacement kernel.",
                "role": "system",
            },
            {
                "content": _user_content(reference_code, selected_context, verifier_feedback),
                "role": "user",
            },
            {
                "content": kernel_code,
                "role": "assistant",
            },
        ],
        "output_kernel_sha256": candidate.get("kernel_sha256"),
        "sample_id": _sample_id(row, view),
        "skill_version": context.get("core_skill_version"),
        "source_trace_id": row.get("trace_id"),
        "view": view,
    }


def export_static_sft(rounds_jsonl, out_jsonl, include_failed=False):
    rounds_path = Path(rounds_jsonl)
    run_root = rounds_path.parent
    samples = []
    for row in _read_jsonl(rounds_path):
        if not include_failed and not _strict_pass(row):
            continue
        samples.append(_build_sample(run_root, row))

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for sample in samples:
            f.write(json.dumps(sample, sort_keys=True) + "\n")
    return len(samples)
