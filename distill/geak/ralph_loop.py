"""Clean-context Ralph-style search loop for kernel generation."""

from __future__ import annotations

import json
from copy import deepcopy
import uuid

from opus_client import extract_last_code_block

from geak.kernelbook.online_lessons import write_online_lesson
from geak.scoreboard import Scoreboard, is_strict_pass
from geak.verdicts import classify_verdict, is_infra_failure, feedback_hint

INFRA_RETRIES = 2


def _hardware_block(hardware_profile):
    if not hardware_profile:
        return "Hardware profile: unspecified"
    if not isinstance(hardware_profile, dict):
        return f"Hardware profile:\n- name: {hardware_profile}"
    lines = ["Hardware profile:"]
    ordered = ["name", "backend", "dsl", "grid_limit", "ub_hint", "compiler", "device"]
    seen = set()
    for key in ordered:
        value = hardware_profile.get(key)
        if value not in (None, ""):
            lines.append(f"- {key}: {value}")
            seen.add(key)
    for key in sorted(hardware_profile):
        if key in seen or key == "notes":
            continue
        value = hardware_profile.get(key)
        if value not in (None, ""):
            lines.append(f"- {key}: {value}")
    notes = hardware_profile.get("notes") or []
    if isinstance(notes, str):
        notes = [notes]
    for note in notes:
        lines.append(f"- note: {note}")
    return "\n".join(lines)


def _best_block(board):
    if board.best is None:
        return "Current best kernel: none"
    return "\n".join(
        [
            f"Current best trace: {board.best['trace_id']}",
            f"Current best speedup: {board.best['speedup']}",
            "Current best kernel:",
            board.best["kernel_code"] or "",
        ]
    )


def _snippet_block(context):
    lines = []
    for snippet in context.get("snippets") or []:
        lines.append(f"### {snippet.get('path', 'snippet')}")
        lines.append(snippet.get("text", ""))
    return "\n".join(lines)


def _build_messages(problem, system_prompt, board, context, last_feedback, hardware_profile=None):
    user_parts = [
        problem.get("prompt_text") or problem.get("prompt") or "Write an optimized Triton Ascend kernel.",
        "Reference code:",
        problem.get("reference_code") or problem.get("reference") or "",
        _hardware_block(hardware_profile),
        _best_block(board),
        "Selected KernelBook references:",
        _snippet_block(context),
        "Scoreboard summary:",
        json.dumps(board.summary(), sort_keys=True),
    ]
    if last_feedback:
        user_parts.extend(["Last feedback:", last_feedback])
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def _record_trace(
    trace_recorder,
    problem,
    idx,
    context,
    code,
    verdict,
    prompt_text,
    response_text,
    raw_events,
    feedback_text,
    tap_trace_path=None,
    tap_trace_ref=None,
):
    if trace_recorder is None:
        return None
    return trace_recorder.record_round(
        problem=problem,
        round_info={"phase": "ralph", "idx": idx},
        context=context,
        candidate={"kernel_code": code},
        verdict=verdict,
        prompt_text=prompt_text,
        response_text=response_text,
        raw_events=raw_events or None,
        feedback_text=feedback_text,
        tap_trace_path=tap_trace_path,
        tap_trace_ref=tap_trace_ref,
    )


def _normalize_verdict(verdict):
    normalized = dict(verdict or {})
    if not is_strict_pass(normalized) and not normalized.get("failure_category"):
        normalized["failure_category"] = classify_verdict(normalized)
    return normalized


def _last_failure_from(verdict):
    if is_strict_pass(verdict) or verdict.get("failure_category") == "pass":
        return None
    return verdict.get("failure_category")


def _resolve_tap_trace_path(tap_trace_path):
    if callable(tap_trace_path):
        return tap_trace_path()
    return tap_trace_path


def run_ralph_search(
    problem,
    ask_fn,
    eval_fn,
    kernelbook_context_fn,
    trace_recorder=None,
    max_iters=3,
    system_prompt="You are an expert Triton Ascend kernel engineer.",
    trace_context_extras=None,
    tap_trace_path=None,
    tap_trace_ref=None,
    kernelbook_root=None,
    run_id=None,
    hardware_profile=None,
):
    board = Scoreboard()
    rounds = []
    last_feedback = None
    last_failure = None

    for idx in range(max_iters):
        if idx == 0:
            phase = "generate"
        elif board.best is None:
            phase = "repair"
        else:
            phase = "optimize"
        context = kernelbook_context_fn(
            op_signature=problem.get("op_signature", []),
            failure=last_failure,
            phase=phase,
            arch=(hardware_profile or {}).get("name") if isinstance(hardware_profile, dict) else hardware_profile,
        )
        trace_context = {
            "external_skill_refs": context.get("external_skill_refs", []),
            "lesson_refs": context.get("lesson_refs", []),
            "static_snippets": [snippet.get("path") for snippet in context.get("snippets", [])],
            "tool_queries": context.get("tool_queries", []),
        }
        for key in ("native_skill_manifest", "teacher_runtime"):
            if key in context:
                trace_context[key] = context[key]
        if trace_context_extras:
            trace_context.update(trace_context_extras)
        if hardware_profile:
            trace_context["hardware_profile"] = deepcopy(hardware_profile)
        messages = _build_messages(
            problem,
            system_prompt,
            board,
            context,
            last_feedback,
            hardware_profile=hardware_profile,
        )
        prompt_text = json.dumps(messages, ensure_ascii=False, indent=2)

        try:
            response_text, raw_events = ask_fn(messages)
        except Exception as exc:
            verdict = {
                "correct": False,
                "failure_category": "ask_error",
                "error_message": str(exc),
            }
            _record_trace(
                trace_recorder,
                problem,
                idx,
                trace_context,
                None,
                verdict,
                prompt_text,
                None,
                None,
                None,
                tap_trace_path=_resolve_tap_trace_path(tap_trace_path),
                tap_trace_ref=tap_trace_ref,
            )
            rounds.append(
                {
                    "idx": idx,
                    "kernel_code": None,
                    "scoreboard": board.summary(),
                    "verdict": verdict,
                }
            )
            break

        code = extract_last_code_block(response_text)
        ref_code = problem.get("reference_code") or problem.get("reference") or ""
        # Retry transient Ascend device faults (aicore watchdog / reference crash) so
        # infra noise is never recorded as a correctness verdict against the kernel.
        for _attempt in range(INFRA_RETRIES + 1):
            try:
                verdict = eval_fn(
                    ref_code,
                    code,
                    f"{problem.get('name', 'problem')}_ralph_{idx}_{uuid.uuid4().hex[:8]}",
                    problem.get("entry_point", "Model"),
                )
            except Exception as exc:
                verdict = {
                    "correct": False,
                    "failure_category": "eval_error",
                    "error_message": str(exc),
                }
            if not is_infra_failure(verdict):
                break
        verdict = _normalize_verdict(verdict)
        trace_id = _record_trace(
            trace_recorder,
            problem,
            idx,
            trace_context,
            code,
            verdict,
            prompt_text,
            response_text,
            raw_events,
            last_feedback,
            tap_trace_path=_resolve_tap_trace_path(tap_trace_path),
            tap_trace_ref=tap_trace_ref,
        )
        row = board.add_candidate(trace_id or f"round_{idx}", code, verdict)
        online_lesson = None
        if kernelbook_root is not None:
            online_lesson = write_online_lesson(
                kernelbook_root,
                run_id=run_id or "ralph",
                problem=problem,
                round_idx=idx,
                phase=phase,
                verdict=verdict,
                candidate={"kernel_code": code},
                hardware_profile=hardware_profile,
                source_trace_id=trace_id,
            )
        rounds.append(
            {
                "idx": idx,
                "kernel_code": code,
                "online_lesson": deepcopy(online_lesson),
                "scoreboard": deepcopy(row),
                "verdict": deepcopy(verdict),
            }
        )
        last_feedback = feedback_hint(verdict) or json.dumps(verdict, sort_keys=True)
        last_failure = _last_failure_from(verdict)

    return {
        "best": deepcopy(board.best) if board.best is not None else {},
        "rounds": deepcopy(rounds),
        "scoreboard": board.summary(),
    }
