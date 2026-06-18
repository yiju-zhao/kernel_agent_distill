"""Mine reusable lessons from GEAK trace rounds."""

from __future__ import annotations

import json
from pathlib import Path


def _load_rounds(path):
    rows = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _strict_pass(row):
    verdict = row.get("verdict") or {}
    return (
        verdict.get("correct") is True
        and verdict.get("ast_compliant") is True
        and verdict.get("decoy_kernel") is False
    )


def _same_problem(before, after):
    before_problem = before.get("problem") or {}
    after_problem = after.get("problem") or {}
    return before_problem.get("name") == after_problem.get("name")


def _lesson_id(before, after):
    return f"lesson_{before.get('trace_id', 'unknown')}_to_{after.get('trace_id', 'unknown')}"


def _claim(after):
    return (
        ((after.get("decision_summary") or {}).get("actual_fix"))
        or "The next candidate became strict-pass."
    )


def mine_lessons(rounds_jsonl):
    lessons = []
    rows = _load_rounds(rounds_jsonl)
    for before, after in zip(rows, rows[1:]):
        before_verdict = before.get("verdict") or {}
        if not _same_problem(before, after):
            continue
        if before_verdict.get("correct") is not False or not _strict_pass(after):
            continue

        failure = before_verdict.get("failure_category")
        before_candidate = before.get("candidate") or {}
        after_candidate = after.get("candidate") or {}
        before_problem = before.get("problem") or {}
        lesson = {
            "id": _lesson_id(before, after),
            "claim": _claim(after),
            "scope": {
                "ops": before_problem.get("op_signature", []),
                "failures": [failure] if failure else [],
            },
            "evidence": {
                "positive_traces": [
                    {
                        "before": before.get("trace_id"),
                        "after": after.get("trace_id"),
                        "failure_category": failure,
                        "before_kernel_sha256": before_candidate.get("kernel_sha256"),
                        "after_kernel_sha256": after_candidate.get("kernel_sha256"),
                    }
                ],
            },
            "confidence": 0.8,
        }
        lessons.append(lesson)
    return lessons


def write_lessons(lessons, out_dir):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for lesson in lessons:
        path = out_path / f"{lesson['id']}.json"
        path.write_text(json.dumps(lesson, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths
