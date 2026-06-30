"""Runner glue for native-skill teacher runs with claude-tap provenance."""

from __future__ import annotations

from copy import deepcopy

from geak.claude_tap_live import ClaudeTapLiveAsk
from geak.ralph_loop import run_ralph_search


def native_skill_manifest(
    source_name,
    source_commit,
    enabled_skills,
    runtime="claude-code",
    source_url="",
    mode="native",
):
    """Build a serializable manifest for enabled native skills."""
    skills = [str(skill) for skill in enabled_skills or [] if str(skill).strip()]
    if not source_name:
        raise ValueError("source_name is required")
    if not source_commit:
        raise ValueError("source_commit is required")
    if not skills:
        raise ValueError("enabled_skills must not be empty")
    return {
        "enabled_skills": skills,
        "mode": mode,
        "runtime": runtime,
        "source_commit": str(source_commit),
        "source_name": str(source_name),
        "source_url": str(source_url or ""),
    }


def build_claude_tap_command(base_command, tap_client=None):
    """Return a claude-tap wrapper command for documentation and launchers."""
    command = ["claude-tap"]
    if tap_client:
        command.extend(["--tap-client", str(tap_client)])
    command.append("--")
    command.extend(str(item) for item in base_command)
    return command


def make_claude_tap_live_ask(
    tap_bin="claude-tap",
    client="claude",
    client_args=None,
    trace_root=None,
    timeout_seconds=1800,
    extra_env=None,
):
    """Create a live ask_fn that runs the teacher through claude-tap."""
    return ClaudeTapLiveAsk(
        tap_bin=tap_bin,
        client=client,
        client_args=client_args,
        trace_root=trace_root,
        timeout_seconds=timeout_seconds,
        extra_env=extra_env,
    )


def _context_with_native_manifest(kernelbook_context_fn, manifest):
    def _wrapped_context(**kwargs):
        context = dict(kernelbook_context_fn(**kwargs) or {})
        context["native_skill_manifest"] = deepcopy(manifest)
        context["teacher_runtime"] = manifest.get("runtime")
        return context

    return _wrapped_context


def run_native_skill_teacher(
    problem,
    ask_fn,
    eval_fn,
    kernelbook_context_fn,
    native_manifest,
    trace_recorder=None,
    tap_trace_path=None,
    max_iters=3,
    system_prompt="You are an expert Triton Ascend kernel engineer with native skills enabled.",
    kernelbook_root=None,
    run_id=None,
    hardware_profile=None,
):
    """Run the strongest-teacher path while recording native skill provenance.

    `ask_fn` is intentionally injectable. Production callers can wrap Claude
    Code or Codex with claude-tap outside this function, while tests can pass a
    deterministic fake teacher.
    """
    manifest = deepcopy(native_manifest)
    return run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=_context_with_native_manifest(kernelbook_context_fn, manifest),
        trace_recorder=trace_recorder,
        max_iters=max_iters,
        system_prompt=system_prompt,
        trace_context_extras={"native_skill_manifest": manifest, "teacher_runtime": manifest.get("runtime")},
        tap_trace_path=tap_trace_path,
        kernelbook_root=kernelbook_root,
        run_id=run_id,
        hardware_profile=hardware_profile,
    )
