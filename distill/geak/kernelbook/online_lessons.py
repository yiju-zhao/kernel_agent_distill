"""Template-based online KernelBook lessons from evaluated candidates."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from geak.scoreboard import is_strict_pass
from geak.tracing import safe_component
from geak.verdicts import is_infra_failure


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def _hardware_name(hardware_profile):
    if isinstance(hardware_profile, dict):
        return str(hardware_profile.get("name") or hardware_profile.get("hardware") or "").strip()
    return str(hardware_profile or "").strip()


def _backend(hardware_profile):
    if isinstance(hardware_profile, dict):
        return str(hardware_profile.get("backend") or "ascend")
    return "ascend"


def _dsl(hardware_profile):
    if isinstance(hardware_profile, dict):
        return str(hardware_profile.get("dsl") or "triton_ascend")
    return "triton_ascend"


def _sha256(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _lesson_role(verdict):
    if is_strict_pass(verdict):
        return "optimizer"
    if verdict.get("failure_category") in {"slow_perf"}:
        return "optimizer"
    return "verifier"


def _lesson_title(problem, verdict, hardware):
    status = "strict_pass" if is_strict_pass(verdict) else verdict.get("failure_category") or "failure"
    suffix = f" on {hardware}" if hardware else ""
    return f"{problem.get('name', 'problem')} {status}{suffix}"


def _lesson_body(problem, round_idx, phase, verdict, candidate, hardware_profile, source_trace_id):
    hardware = _hardware_name(hardware_profile) or "unknown_hardware"
    lines = [
        f"# {_lesson_title(problem, verdict, hardware)}",
        "",
        f"- problem: {problem.get('name', 'problem')}",
        f"- round_idx: {round_idx}",
        f"- phase: {phase}",
        f"- hardware: {hardware}",
        f"- strict_pass: {is_strict_pass(verdict)}",
        f"- failure_category: {verdict.get('failure_category') or 'none'}",
        f"- speedup: {verdict.get('speedup')}",
        f"- source_trace_id: {source_trace_id or 'unknown'}",
        f"- kernel_sha256: {_sha256((candidate or {}).get('kernel_code'))}",
        "",
        "## Lesson",
    ]
    if is_strict_pass(verdict):
        lines.append("This candidate passed strict correctness on the target hardware. Reuse the launch shape, masking, accumulation, and epilogue pattern only when the op signature and shapes match.")
    else:
        failure = verdict.get("failure_category") or "unknown"
        lines.append(f"This candidate failed with `{failure}` on the target hardware. Avoid repeating the same pattern unless the root cause has been fixed.")
    error_message = verdict.get("error_message")
    if error_message:
        lines.extend(["", "## Verifier Feedback", str(error_message)[:2000]])
    return "\n".join(lines).rstrip() + "\n"


def write_online_lesson(
    kernelbook_root,
    run_id,
    problem,
    round_idx,
    phase,
    verdict,
    candidate,
    hardware_profile=None,
    source_trace_id=None,
):
    """Write one evaluated-round lesson and sidecar metadata."""
    if is_infra_failure(verdict):
        return None

    root = Path(kernelbook_root)
    problem_name = safe_component(str(problem.get("name") or "problem"))
    failure = verdict.get("failure_category") or ("pass" if is_strict_pass(verdict) else "unknown")
    filename = f"{round_idx:03d}_{safe_component(failure)}_{int(time.time())}.md"
    rel_path = Path("online_lessons") / safe_component(str(run_id or "run")) / problem_name / filename
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)

    hardware = _hardware_name(hardware_profile)
    ops = _as_list(problem.get("op_signature"))
    metadata = {
        "backend": [_backend(hardware_profile)],
        "dsl": _dsl(hardware_profile),
        "failures": [] if is_strict_pass(verdict) else [failure],
        "hardware": [hardware] if hardware else [],
        "kind": "lesson",
        "ops": ops,
        "phase": phase,
        "role": _lesson_role(verdict),
        "source_commit": str(run_id or "run"),
        "source_name": "online",
        "source_path": rel_path.as_posix(),
        "source_trace_id": source_trace_id,
        "status": "online_lesson",
        "strict_pass": is_strict_pass(verdict),
        "speedup": verdict.get("speedup"),
    }
    text = _lesson_body(problem, round_idx, phase, verdict, candidate, hardware_profile, source_trace_id)
    path.write_text(text, encoding="utf-8")
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(metadata, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "path": rel_path.as_posix(),
        "metadata": metadata,
        "text": text,
    }
