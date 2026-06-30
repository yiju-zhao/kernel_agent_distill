"""Goal-driven Codex teacher loop with claude-tap provenance."""

from __future__ import annotations

from copy import deepcopy
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

from opus_client import extract_last_code_block

from geak.claude_tap_live import _replace_prompt_placeholders
from geak.kernelbook.online_lessons import write_online_lesson
from geak.reflector import build_feedback
from geak.scoreboard import Scoreboard, is_strict_pass
from geak.verdicts import classify_verdict


_SESSION_ID_RE = re.compile(r"\bsession id:\s*([0-9a-fA-F-]{36})\b")


def extract_codex_session_id(text):
    match = _SESSION_ID_RE.search(text or "")
    return match.group(1) if match else None


def _resolve_binary(path_or_name):
    value = str(path_or_name)
    if os.sep in value or (os.altsep and os.altsep in value):
        return str(Path(value).expanduser().resolve())
    return value


class CodexTapSession:
    """Run one resumable Codex session through claude-tap.

    Each turn gets its own tap run directory and SQLite trace. The Codex session
    id is parsed from the first turn's stderr and reused with `codex exec resume`
    for later turns, so the model keeps the active `/goal` state and conversation
    context while the Python harness performs NPU evaluation between turns.
    """

    def __init__(
        self,
        tap_bin="claude-tap",
        trace_root=None,
        initial_args=None,
        resume_args=None,
        timeout_seconds=2400,
        cwd=None,
        extra_env=None,
        store_stream_events=False,
    ):
        self.tap_bin = _resolve_binary(tap_bin)
        self.trace_root = Path(trace_root or ".claude_tap_runs")
        self.initial_args = list(initial_args or [
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "workspace-write",
            "-c",
            'approval_policy="never"',
            "--model",
            "gpt-5.5",
            "{prompt}",
        ])
        self.resume_args = list(resume_args or [
            "exec",
            "resume",
            "--skip-git-repo-check",
            "-c",
            'approval_policy="never"',
            "--model",
            "gpt-5.5",
            "{session_id}",
            "{prompt}",
        ])
        self.timeout_seconds = timeout_seconds
        self.cwd = str(Path(cwd).resolve()) if cwd else None
        self.extra_env = dict(extra_env or {})
        self.store_stream_events = store_stream_events
        self.session_id = None
        self.last_tap_trace_path = None
        self.last_command = None

    def tap_trace_path(self):
        return self.last_tap_trace_path

    def _client_args(self, prompt, prompt_file, output_file, resume):
        template = self.resume_args if resume else self.initial_args
        replaced = []
        used_prompt = False
        for arg in template:
            value = str(arg)
            if "{session_id}" in value:
                if not self.session_id:
                    raise RuntimeError("cannot resume Codex session before session_id is known")
                value = value.replace("{session_id}", self.session_id)
            if "{output_last_message}" in value:
                value = value.replace("{output_last_message}", str(output_file))
            replaced.append(value)
        replaced, used_prompt = _replace_prompt_placeholders(replaced, prompt, prompt_file)
        if "--output-last-message" not in replaced:
            insert_at = 1 if replaced[:1] == ["exec"] else len(replaced)
            if len(replaced) >= 2 and replaced[:2] == ["exec", "resume"]:
                insert_at = 2
            replaced[insert_at:insert_at] = ["--output-last-message", str(output_file)]
        if "{prompt_file}" not in " ".join(template) and not used_prompt:
            replaced.append(prompt)
        return replaced

    def run(self, prompt, resume=False):
        run_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        run_dir = self.trace_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        prompt_file = run_dir / "prompt.md"
        prompt_file.write_text((prompt or "") + "\n", encoding="utf-8")
        output_file = run_dir / "last_message.txt"
        db_path = run_dir / "traces.sqlite3"

        command = [
            self.tap_bin,
            "--tap-client",
            "codex",
            "--tap-no-live",
            "--tap-no-open",
            "--tap-no-update-check",
            "--tap-max-traces",
            "0",
        ]
        if self.store_stream_events:
            command.append("--tap-store-stream-events")
        command.append("--")
        command.extend(self._client_args(prompt, prompt_file, output_file, resume=resume))
        self.last_command = command

        env = dict(os.environ)
        env.update(self.extra_env)
        env["CLOUDTAP_DB"] = str(db_path)
        env.setdefault("PYTHONUNBUFFERED", "1")

        result = subprocess.run(
            command,
            cwd=self.cwd or run_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=self.timeout_seconds,
        )
        (run_dir / "stdout.txt").write_text(result.stdout or "", encoding="utf-8")
        (run_dir / "stderr.txt").write_text(result.stderr or "", encoding="utf-8")
        (run_dir / "command.json").write_text(
            json.dumps(
                {
                    "command": command,
                    "returncode": result.returncode,
                    "tap_db": str(db_path),
                    "session_id": self.session_id,
                    "resume": resume,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        self.last_tap_trace_path = run_dir

        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(f"codex tap command failed with code {result.returncode}: {detail}")

        found_session = extract_codex_session_id(result.stderr)
        if found_session:
            self.session_id = found_session

        if output_file.exists() and output_file.read_text(encoding="utf-8").strip():
            return output_file.read_text(encoding="utf-8"), None
        return result.stdout, None


def _snippet_block(context):
    lines = []
    for snippet in context.get("snippets") or []:
        lines.append(f"### {snippet.get('path', 'snippet')}")
        lines.append(snippet.get("text", ""))
    return "\n".join(lines)


def _best_block(board):
    if board.best is None:
        return "Current best strict-pass kernel: none"
    return "\n".join(
        [
            f"Current best trace: {board.best['trace_id']}",
            f"Current best speedup: {board.best['speedup']}",
            "Current best strict-pass kernel:",
            board.best["kernel_code"] or "",
        ]
    )


def _hardware_block(hardware_profile):
    if not hardware_profile:
        return "Hardware profile: unspecified"
    if not isinstance(hardware_profile, dict):
        return f"Hardware profile:\n- name: {hardware_profile}"
    lines = ["Hardware profile:"]
    ordered = ["name", "backend", "dsl", "grid_limit", "ub_hint", "compiler", "device"]
    seen = set()
    for key in ordered:
        if key in hardware_profile and hardware_profile[key] not in (None, ""):
            lines.append(f"- {key}: {hardware_profile[key]}")
            seen.add(key)
    for key in sorted(hardware_profile):
        if key in seen or key == "notes":
            continue
        value = hardware_profile[key]
        if value not in (None, ""):
            lines.append(f"- {key}: {value}")
    notes = hardware_profile.get("notes") or []
    if isinstance(notes, str):
        notes = [notes]
    for note in notes:
        lines.append(f"- note: {note}")
    return "\n".join(lines)


def _goal_text(problem, patience, target_speedup):
    target = (
        f"Stop once speedup >= {target_speedup}."
        if target_speedup is not None
        else f"After the first strict pass, stop after {patience} consecutive evaluated attempts fail to improve the best strict-pass speedup."
    )
    return (
        f"/goal Optimize Triton Ascend kernel for problem {problem.get('name', 'problem')}. "
        "First produce a strict-pass kernel where correct=true, ast_compliant=true, and decoy_kernel=false. "
        "Then keep improving speedup while preserving strict-pass correctness. "
        "Never accept a faster wrong or decoy kernel. "
        f"{target}"
    )


def build_initial_prompt(
    problem,
    system_prompt,
    context,
    board,
    patience=2,
    target_speedup=None,
    hardware_profile=None,
):
    return "\n\n".join(
        [
            _goal_text(problem, patience=patience, target_speedup=target_speedup),
            "This is an external-harness-driven goal. In this turn, produce exactly one candidate implementation and then stop. Do not keep iterating internally, do not wait for local benchmark access, and do not ask follow-up questions. The harness will run the NPU verifier/benchmark and resume this same session with the verdict.",
            "Use the installed Codex native skills `kernel-generator`, `kernel-verifier`, `latency-optimizer`, and `triton-ascend-conv` when relevant before producing code.",
            _hardware_block(hardware_profile),
            "SYSTEM:",
            system_prompt,
            "USER TASK:",
            problem.get("prompt_text") or problem.get("prompt") or "Write an optimized Triton Ascend kernel.",
            "Reference code:",
            problem.get("reference_code") or problem.get("reference") or "",
            _best_block(board),
            "Selected external references:",
            _snippet_block(context),
            "Scoreboard summary:",
            json.dumps(board.summary(), sort_keys=True),
            "Return one complete runnable Python file in the final ```python block.",
        ]
    )


def build_feedback_prompt(problem, verdict, board, context, patience, no_improve, target_speedup, hardware_profile=None):
    feedback = build_feedback(verdict)
    parts = [
        "Continue the active /goal for this kernel optimization task.",
        "This is one external-harness turn: produce exactly one revised complete Python implementation and then stop. The harness will run the NPU verifier/benchmark and resume you with the next verdict.",
        _hardware_block(hardware_profile),
        feedback,
        _best_block(board),
        "Selected KernelBook references for this turn:",
        _snippet_block(context or {}),
        "Scoreboard summary:",
        json.dumps(board.summary(), sort_keys=True),
        f"No-improvement attempts after first strict pass: {no_improve}/{patience}.",
    ]
    if target_speedup is not None:
        parts.append(f"Target speedup: {target_speedup}.")
    parts.append("Return one complete runnable Python file in the final ```python block.")
    return "\n\n".join(parts)


def _trace_context(context, extras):
    out = {
        "external_skill_refs": context.get("external_skill_refs", []),
        "lesson_refs": context.get("lesson_refs", []),
        "static_snippets": [snippet.get("path") for snippet in context.get("snippets", [])],
        "tool_queries": context.get("tool_queries", []),
    }
    out.update(extras or {})
    return out


def _normalize_verdict(verdict):
    normalized = dict(verdict or {})
    if not is_strict_pass(normalized) and not normalized.get("failure_category"):
        normalized["failure_category"] = classify_verdict(normalized)
    return normalized


def _last_failure(verdict):
    if is_strict_pass(verdict) or verdict.get("failure_category") == "pass":
        return None
    return verdict.get("failure_category")


def run_codex_goal_search(
    problem,
    session,
    eval_fn,
    kernelbook_context_fn,
    native_manifest,
    trace_recorder=None,
    safety_max_evals=20,
    patience=2,
    target_speedup=None,
    system_prompt="You are an expert Triton Ascend kernel engineer.",
    progress_fn=None,
    kernelbook_root=None,
    run_id=None,
    hardware_profile=None,
):
    board = Scoreboard()
    rounds = []
    last_failure = None
    last_verdict = None
    no_improve = 0
    stop_reason = "safety_max_evals"
    manifest = deepcopy(native_manifest)
    extras = {
        "hardware_profile": deepcopy(hardware_profile) if hardware_profile else {},
        "native_skill_manifest": manifest,
        "teacher_runtime": manifest.get("runtime"),
    }

    for idx in range(safety_max_evals):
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
        trace_context = _trace_context(context or {}, extras)
        if idx == 0:
            prompt = build_initial_prompt(
                problem,
                system_prompt,
                context or {},
                board,
                patience=patience,
                target_speedup=target_speedup,
                hardware_profile=hardware_profile,
            )
        else:
            prompt = build_feedback_prompt(
                problem,
                last_verdict or {},
                board,
                context or {},
                patience=patience,
                no_improve=no_improve,
                target_speedup=target_speedup,
                hardware_profile=hardware_profile,
            )

        if progress_fn is not None:
            progress_fn({"event": "ask_start", "idx": idx, "phase": phase})
        try:
            response_text, raw_events = session.run(prompt, resume=idx > 0)
        except Exception as exc:
            verdict = {"correct": False, "failure_category": "ask_error", "error_message": str(exc)}
            if trace_recorder is not None:
                trace_recorder.record_round(
                    problem=problem,
                    round_info={"phase": "codex_goal", "idx": idx},
                    context=trace_context,
                    candidate={"kernel_code": None},
                    verdict=verdict,
                    prompt_text=prompt,
                    response_text=None,
                    raw_events=None,
                    feedback_text=None,
                    tap_trace_path=session.tap_trace_path(),
                )
            rounds.append({"idx": idx, "kernel_code": None, "scoreboard": board.summary(), "verdict": verdict})
            stop_reason = "ask_error"
            break

        code = extract_last_code_block(response_text)
        if progress_fn is not None:
            progress_fn(
                {
                    "event": "ask_done",
                    "idx": idx,
                    "phase": phase,
                    "has_code": bool(code),
                    "session_id": session.session_id,
                }
            )
        try:
            if progress_fn is not None:
                progress_fn({"event": "eval_start", "idx": idx, "phase": phase})
            verdict = eval_fn(
                problem.get("reference_code") or problem.get("reference") or "",
                code,
                f"{problem.get('name', 'problem')}_goal_{idx}_{uuid.uuid4().hex[:8]}",
                problem.get("entry_point", "Model"),
            )
        except Exception as exc:
            verdict = {"correct": False, "failure_category": "eval_error", "error_message": str(exc)}
        verdict = _normalize_verdict(verdict)
        if progress_fn is not None:
            progress_fn(
                {
                    "event": "eval_done",
                    "idx": idx,
                    "phase": phase,
                    "correct": verdict.get("correct"),
                    "strict_pass": is_strict_pass(verdict),
                    "speedup": verdict.get("speedup"),
                    "failure_category": verdict.get("failure_category"),
                }
            )

        trace_id = None
        if trace_recorder is not None:
            trace_id = trace_recorder.record_round(
                problem=problem,
                round_info={"phase": "codex_goal", "idx": idx},
                context=trace_context,
                candidate={"kernel_code": code},
                verdict=verdict,
                prompt_text=prompt,
                response_text=response_text,
                raw_events=raw_events or None,
                feedback_text=None if idx == 0 else build_feedback(verdict),
                tap_trace_path=session.tap_trace_path(),
            )
        row = board.add_candidate(trace_id or f"round_{idx}", code, verdict)
        online_lesson = None
        if kernelbook_root is not None:
            online_lesson = write_online_lesson(
                kernelbook_root,
                run_id=run_id or "codex_goal",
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
        last_verdict = verdict
        last_failure = _last_failure(verdict)

        if row["became_best"]:
            no_improve = 0
        elif board.best is not None:
            no_improve += 1

        if board.best is not None and target_speedup is not None and (board.best["speedup"] or 0) >= target_speedup:
            stop_reason = "target_speedup"
            break
        if board.best is not None and no_improve >= patience:
            stop_reason = "patience"
            break

    return {
        "best": deepcopy(board.best) if board.best is not None else {},
        "rounds": deepcopy(rounds),
        "scoreboard": board.summary(),
        "stop_reason": stop_reason,
        "codex_session_id": session.session_id,
        "safety_max_evals": safety_max_evals,
        "patience": patience,
        "target_speedup": target_speedup,
    }
