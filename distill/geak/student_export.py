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


def _is_relative_to(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _read_artifact(run_root, rel, allowed_prefix):
    if not rel:
        return ""
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"invalid artifact ref: {rel}")

    root = Path(run_root).resolve()
    allowed_root = (root / allowed_prefix).resolve()
    path = (root / rel_path).resolve()
    if not _is_relative_to(path, root) or not _is_relative_to(path, allowed_root):
        raise ValueError(f"invalid artifact ref: {rel}")
    return path.read_text()


def _strict_pass(row):
    verdict = row.get("verdict") or {}
    return (
        verdict.get("correct") is True
        and verdict.get("ast_compliant") is True
        and verdict.get("decoy_kernel") is False
    )


def _legacy_view_name(row):
    round_info = row.get("round") or {}
    if round_info.get("idx") == 0:
        return "initial_sft"
    return "repair_sft"


def _problem_name(row):
    return (row.get("problem") or {}).get("name")


def _same_problem(left, right):
    name = _problem_name(left)
    return name is not None and name == _problem_name(right)


def _sample_id(row, view):
    trace_id = row.get("trace_id") or "unknown_trace"
    round_idx = (row.get("round") or {}).get("idx")
    return f"{trace_id}:{view}:{round_idx}"


def _problem_metadata(row):
    problem = row.get("problem") or {}
    return {
        "name": problem.get("name"),
        "op_signature": problem.get("op_signature", []),
    }


def _selected_context(row):
    return {
        "context": row.get("context") or {},
        "problem": _problem_metadata(row),
    }


def _verifier_feedback(row):
    return {
        "decision_summary": row.get("decision_summary") or {},
        "feedback_text": row.get("feedback_text"),
        "preflight": row.get("preflight"),
        "verdict": row.get("verdict") or {},
    }


def _user_content(reference_code, selected_context, verifier_feedback):
    return "\n\n".join([
        "Reference code:\n" + reference_code,
        "Selected context JSON:\n" + json.dumps(selected_context, sort_keys=True),
        "Verifier feedback JSON:\n" + json.dumps(verifier_feedback, sort_keys=True),
    ])


def _repair_user_content(
    reference_code,
    selected_context,
    previous_kernel_code,
    previous_verifier_feedback,
    fixed_problem_metadata,
):
    parts = [
        "Reference code:\n" + reference_code,
        "Selected context JSON:\n" + json.dumps(selected_context, sort_keys=True),
        "Previous kernel code:\n" + previous_kernel_code,
        "Previous verifier feedback JSON:\n" + json.dumps(previous_verifier_feedback, sort_keys=True),
    ]
    feedback_text = previous_verifier_feedback.get("feedback_text")
    if feedback_text:
        parts.append("Previous feedback text:\n" + feedback_text)
    parts.append("Fixed problem metadata JSON:\n" + json.dumps(fixed_problem_metadata, sort_keys=True))
    return "\n\n".join(parts)


def _label_quality(row):
    verdict = row.get("verdict") or {}
    return {
        "ast_compliant": verdict.get("ast_compliant") is True,
        "correct": verdict.get("correct") is True,
        "decoy_kernel": verdict.get("decoy_kernel") is True,
        "raw_cot_excluded": True,
        "strict_pass": _strict_pass(row),
    }


def _sample(
    row,
    view,
    user_content,
    assistant_content,
):
    context = row.get("context") or {}
    candidate = row.get("candidate") or {}
    return {
        "label_quality": _label_quality(row),
        "messages": [
            {
                "content": "You are optimizing a PyTorch model by writing a replacement kernel.",
                "role": "system",
            },
            {
                "content": user_content,
                "role": "user",
            },
            {
                "content": assistant_content,
                "role": "assistant",
            },
        ],
        "output_kernel_sha256": candidate.get("kernel_sha256"),
        "sample_id": _sample_id(row, view),
        "skill_version": context.get("core_skill_version"),
        "source_trace_id": row.get("trace_id"),
        "view": view,
    }


def _build_sample(run_root, row, view):
    problem = row.get("problem") or {}
    candidate = row.get("candidate") or {}
    reference_code = _read_artifact(
        run_root,
        problem.get("reference_code_ref"),
        Path("artifacts") / "references",
    )
    kernel_code = _read_artifact(
        run_root,
        candidate.get("kernel_ref"),
        Path("artifacts") / "kernels",
    )
    return _sample(
        row,
        view,
        _user_content(reference_code, _selected_context(row), _verifier_feedback(row)),
        kernel_code,
    )


def _build_repair_sample(run_root, previous_row, fixed_row):
    fixed_problem = fixed_row.get("problem") or {}
    previous_candidate = previous_row.get("candidate") or {}
    fixed_candidate = fixed_row.get("candidate") or {}
    reference_code = _read_artifact(
        run_root,
        fixed_problem.get("reference_code_ref"),
        Path("artifacts") / "references",
    )
    previous_kernel_code = _read_artifact(
        run_root,
        previous_candidate.get("kernel_ref"),
        Path("artifacts") / "kernels",
    )
    fixed_kernel_code = _read_artifact(
        run_root,
        fixed_candidate.get("kernel_ref"),
        Path("artifacts") / "kernels",
    )
    previous_verifier_feedback = _verifier_feedback(previous_row)
    return _sample(
        fixed_row,
        "repair_sft",
        _repair_user_content(
            reference_code,
            _selected_context(fixed_row),
            previous_kernel_code,
            previous_verifier_feedback,
            _problem_metadata(fixed_row),
        ),
        fixed_kernel_code,
    )


def export_static_sft(rounds_jsonl, out_jsonl, include_failed=False):
    rounds_path = Path(rounds_jsonl)
    run_root = rounds_path.parent
    samples = []
    rows = _read_jsonl(rounds_path)
    for idx, row in enumerate(rows):
        if _strict_pass(row):
            previous_row = rows[idx - 1] if idx > 0 else None
            if previous_row is not None and _same_problem(previous_row, row) and not _strict_pass(previous_row):
                samples.append(_build_repair_sample(run_root, previous_row, row))
            else:
                samples.append(_build_sample(run_root, row, "initial_sft"))
        elif include_failed:
            samples.append(_build_sample(run_root, row, _legacy_view_name(row)))

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for sample in samples:
            f.write(json.dumps(sample, sort_keys=True) + "\n")
    return len(samples)
