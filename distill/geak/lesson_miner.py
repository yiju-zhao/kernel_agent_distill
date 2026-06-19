"""Mine reusable lessons from GEAK trace rounds."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from geak.verdicts import is_infra_failure


_SKIP_FAILURE_CATEGORIES = {
    "ask_error",
    "remote_timeout_or_disconnect",
    "cann_env_runtime",
}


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
    before_name = _problem_name(before)
    after_name = _problem_name(after)
    return before_name is not None and before_name == after_name


def _skip_failure(before_verdict):
    return (
        before_verdict.get("failure_category") in _SKIP_FAILURE_CATEGORIES
        or is_infra_failure(before_verdict)
    )


def _non_empty_text(value):
    if isinstance(value, str) and value.strip():
        return value
    return None


def _external_ref_id(ref):
    source_name = _non_empty_text(ref.get("source_name"))
    source_commit = _non_empty_text(ref.get("source_commit"))
    source_path = _non_empty_text(ref.get("source_path"))
    if source_name is None or source_commit is None or source_path is None:
        return None
    return f"{source_name}@{source_commit}/{source_path}"


def _external_refs(*rows):
    refs = []
    seen = set()
    for row in rows:
        context = row.get("context") or {}
        for ref in context.get("external_skill_refs") or []:
            ref_id = _external_ref_id(ref)
            if ref_id is not None and ref_id not in seen:
                seen.add(ref_id)
                refs.append(ref_id)
    return sorted(refs)


def _native_skill_manifests(*rows):
    manifests = []
    seen = set()
    for row in rows:
        context = row.get("context") or {}
        manifest = context.get("native_skill_manifest")
        if not isinstance(manifest, dict):
            continue
        key = json.dumps(manifest, sort_keys=True)
        if key not in seen:
            seen.add(key)
            manifests.append(manifest)
    return sorted(manifests, key=lambda item: json.dumps(item, sort_keys=True))


def _tap_trace_refs(*rows):
    refs = []
    seen = set()
    for row in rows:
        artifact_refs = row.get("artifact_refs") or {}
        tap_ref = artifact_refs.get("tap_trace")
        if not isinstance(tap_ref, dict):
            continue
        path = _non_empty_text(tap_ref.get("path"))
        if path is not None and path not in seen:
            seen.add(path)
            refs.append(path)
    return sorted(refs)


def _problem_name(row):
    return _non_empty_text((row.get("problem") or {}).get("name"))


def _trace_id(row):
    return _non_empty_text(row.get("trace_id"))


def _safe_id_part(value):
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value or "")
    cleaned = cleaned.strip("_-")
    return cleaned or "lesson"


def _ops_text(row):
    ops = (row.get("problem") or {}).get("op_signature") or []
    if isinstance(ops, str):
        ops = [ops]
    return "_".join(str(op) for op in ops if str(op).strip())


def _lesson_id(before, after, problem_name, failure):
    before_trace = _trace_id(before)
    after_trace = _trace_id(after)
    readable = _safe_id_part(f"{_ops_text(before) or 'unknown_op'}_{failure or 'unknown_failure'}")
    digest_input = f"{problem_name}|{before_trace}|{after_trace}"
    digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:12]
    return f"{readable}_{digest}"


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
        problem_name = _problem_name(before)
        if not _same_problem(before, after):
            continue
        if _trace_id(before) is None or _trace_id(after) is None:
            continue
        if before_verdict.get("correct") is not False or not _strict_pass(after):
            continue
        if _skip_failure(before_verdict):
            continue

        failure = before_verdict.get("failure_category")
        before_candidate = before.get("candidate") or {}
        after_candidate = after.get("candidate") or {}
        before_problem = before.get("problem") or {}
        lesson = {
            "id": _lesson_id(before, after, problem_name, failure),
            "claim": _claim(after),
            "scope": {
                "ops": before_problem.get("op_signature", []),
                "failures": [failure] if failure else [],
            },
            "evidence": {
                "external_refs": _external_refs(before, after),
                "native_skill_manifests": _native_skill_manifests(before, after),
                "positive_traces": [
                    {
                        "before": before.get("trace_id"),
                        "after": after.get("trace_id"),
                        "failure_category": failure,
                        "before_kernel_sha256": before_candidate.get("kernel_sha256"),
                        "after_kernel_sha256": after_candidate.get("kernel_sha256"),
                    }
                ],
                "tap_trace_refs": _tap_trace_refs(before, after),
            },
            "status": "pending_ablation",
            "confidence": 0.8,
        }
        lessons.append(lesson)
    return lessons


def _planned_lesson_path(out_path, lesson):
    lesson_id = _non_empty_text(lesson.get("id"))
    if lesson_id is None:
        raise ValueError("lesson id is required")
    if "/" in lesson_id or "\\" in lesson_id:
        raise ValueError(f"lesson id must be a filename: {lesson_id}")
    path = out_path / f"{lesson_id}.json"
    resolved_out = out_path.resolve()
    resolved_path = path.resolve()
    if resolved_path.parent != resolved_out:
        raise ValueError(f"lesson path escapes out_dir: {lesson_id}")
    return path, resolved_path


def write_lessons(lessons, out_dir):
    out_path = Path(out_dir)
    planned = []
    seen = set()
    for lesson in lessons:
        path, resolved_path = _planned_lesson_path(out_path, lesson)
        if resolved_path in seen:
            raise ValueError(f"duplicate lesson output path: {path.name}")
        seen.add(resolved_path)
        planned.append((path, lesson))

    out_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for path, lesson in planned:
        path.write_text(json.dumps(lesson, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths
