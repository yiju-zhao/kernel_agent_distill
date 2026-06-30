"""Run the strongest native-skill teacher path with Codex /goal and claude-tap."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geak.codex_goal import CodexTapSession, run_codex_goal_search
from geak.kernelbook.context import build_external_skill_context
from geak.kernelbook.external_skill_ingest import ingest_external_skill_source
from geak.native_skill_runner import native_skill_manifest
from geak.run_native_skill_pilot import DEFAULT_SKILLS, _load_problems, _op_signature, _path
from geak.run_set import SYSTEM, make_eval_fn
from geak.tracing import TraceRecorder


EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
DEFAULT_TAP_BIN = REPO / ".tools" / "claude-tap-venv" / "bin" / "claude-tap"
DEFAULT_EXTERNAL_SOURCE_ROOT = (
    EXP
    / "geak"
    / "external_sources"
    / "ascendopgenagent_triton"
    / "9b4ebd8"
    / "skills"
    / "triton"
)
DEFAULT_SOURCE_COMMIT = "9b4ebd8"
DEFAULT_SOURCE_URL = (
    "https://github.com/brucexi999/AscendOpGenAgent/tree/"
    "add-triton-ascend-conv-skill/skills/triton/triton-ascend-conv"
)


def _json_list(value, label):
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise SystemExit(f"{label} must be a JSON list")
    return [str(item) for item in parsed]


def _codex_initial_args(args):
    if args.codex_args_json:
        return _json_list(args.codex_args_json, "--codex-args-json")
    command = [
        "exec",
        "--skip-git-repo-check",
        "--sandbox",
        args.codex_sandbox,
        "-c",
        'approval_policy="never"',
    ]
    if args.codex_reasoning_effort:
        command.extend(["-c", f'model_reasoning_effort="{args.codex_reasoning_effort}"'])
    command.extend([
        "--model",
        args.codex_model,
        "{prompt}",
    ])
    return command


def _codex_resume_args(args):
    if args.codex_resume_args_json:
        return _json_list(args.codex_resume_args_json, "--codex-resume-args-json")
    command = [
        "exec",
        "resume",
        "--skip-git-repo-check",
        "-c",
        'approval_policy="never"',
    ]
    if args.codex_reasoning_effort:
        command.extend(["-c", f'model_reasoning_effort="{args.codex_reasoning_effort}"'])
    command.extend([
        "--model",
        args.codex_model,
        "{session_id}",
        "{prompt}",
    ])
    return command


def _hardware_profile(args):
    notes = list(args.hardware_note or [])
    if args.hardware_grid_limit is not None:
        notes.append(f"Keep each launch grid dimension <= {args.hardware_grid_limit}.")
    return {
        "backend": args.hardware_backend,
        "dsl": args.hardware_dsl,
        "grid_limit": args.hardware_grid_limit,
        "name": args.hardware_name,
        "notes": notes,
    }


def add_args(parser):
    parser.add_argument("--problems", default=str(EXP / "problems" / "problems_npu_conv.jsonl"))
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--out-dir", default=str(EXP / "results" / "native_skill_codex_goal_pilot"))
    parser.add_argument("--trace-root", default=None)
    parser.add_argument("--run-id", default="native_skill_codex_goal_pilot")
    parser.add_argument("--kernelbook-root", default=None)
    parser.add_argument("--external-source-root", default=str(DEFAULT_EXTERNAL_SOURCE_ROOT))
    parser.add_argument("--source-name", default="ascendopgenagent_triton")
    parser.add_argument("--source-commit", default=DEFAULT_SOURCE_COMMIT)
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL)
    parser.add_argument("--license", default="Apache-2.0")
    parser.add_argument("--native-skill", action="append", default=[])
    parser.add_argument("--tap-bin", default=str(DEFAULT_TAP_BIN if DEFAULT_TAP_BIN.exists() else "claude-tap"))
    parser.add_argument("--tap-timeout-seconds", type=int, default=2400)
    parser.add_argument("--codex-model", default=os.environ.get("CODEX_MODEL", "gpt-5.5"))
    parser.add_argument("--codex-reasoning-effort", default=os.environ.get("CODEX_REASONING_EFFORT", "xhigh"))
    parser.add_argument("--codex-sandbox", default="workspace-write")
    parser.add_argument("--codex-args-json")
    parser.add_argument("--codex-resume-args-json")
    parser.add_argument("--safety-max-evals", type=int, default=20)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--target-speedup", type=float, default=None)
    parser.add_argument("--context-limit", type=int, default=3)
    parser.add_argument("--context-char-budget", type=int, default=1200)
    parser.add_argument("--hardware-name", default=os.environ.get("NPU_HARDWARE", "Ascend910_9362"))
    parser.add_argument("--hardware-backend", default="ascend")
    parser.add_argument("--hardware-dsl", default="triton_ascend")
    parser.add_argument("--hardware-grid-limit", type=int, default=65535)
    parser.add_argument("--hardware-note", action="append", default=[])
    parser.add_argument("--store-stream-events", action="store_true")
    return parser


def main(argv=None):
    args = add_args(argparse.ArgumentParser()).parse_args(argv)
    problems_path = _path(args.problems, base=REPO)
    out_dir = _path(args.out_dir, base=REPO)
    out_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    trace_root = _path(args.trace_root, base=REPO) if args.trace_root else out_dir / "traces"
    kernelbook_root = _path(args.kernelbook_root, base=REPO) if args.kernelbook_root else out_dir / "kernelbook"
    tap_runs_root = out_dir / "claude_tap_runs"

    if args.external_source_root:
        manifest = ingest_external_skill_source(
            _path(args.external_source_root, base=REPO),
            kernelbook_root,
            source_name=args.source_name,
            source_commit=args.source_commit,
            source_url=args.source_url,
            license_name=args.license,
        )
        print(
            f"[codex-goal] ingested external skills: "
            f"source={manifest['source_name']} commit={manifest['source_commit']} "
            f"file_count={manifest['file_count']} searchable_count={manifest['searchable_count']}",
            flush=True,
        )

    enabled_skills = args.native_skill or list(DEFAULT_SKILLS)
    hardware_profile = _hardware_profile(args)
    skill_manifest = native_skill_manifest(
        args.source_name,
        args.source_commit,
        enabled_skills,
        runtime="codex",
        source_url=args.source_url,
    )

    eval_fn = make_eval_fn()
    problems = _load_problems(problems_path, args.limit)
    trace_recorder = TraceRecorder(
        root=trace_root,
        run_id=args.run_id,
        teacher_backend=f"codex/{args.codex_model}+native-skill+claude-tap",
        skill_version=f"{args.source_name}@{args.source_commit}",
        problem_set=problems_path.name,
        goal="codex_goal_performance",
        max_rounds=args.safety_max_evals,
        sandbox={"backend": os.environ.get("EVAL_BACKEND", "local_gpu"), "hardware_profile": hardware_profile},
    )
    trace_recorder.write_manifest()

    print(
        f"[codex-goal] problems={problems_path} limit={len(problems)} "
        f"out={out_dir} trace_root={trace_root} kernelbook={kernelbook_root}",
        flush=True,
    )
    print(
        f"[codex-goal] tap_bin={args.tap_bin} codex_model={args.codex_model} "
        f"safety_max_evals={args.safety_max_evals} patience={args.patience} "
        f"target_speedup={args.target_speedup}",
        flush=True,
    )

    for problem in problems:
        name = problem["name"]
        print(f"=== {name} ===", flush=True)

        problem = dict(problem)
        problem.setdefault("op_signature", _op_signature(problem))
        session = CodexTapSession(
            tap_bin=args.tap_bin,
            trace_root=tap_runs_root / name,
            initial_args=_codex_initial_args(args),
            resume_args=_codex_resume_args(args),
            timeout_seconds=args.tap_timeout_seconds,
            cwd=REPO,
            store_stream_events=args.store_stream_events,
        )

        def kernelbook_context_fn(**kwargs):
            return build_external_skill_context(
                kernelbook_root,
                op_signature=kwargs.get("op_signature") or problem.get("op_signature", []),
                failure=kwargs.get("failure"),
                phase=kwargs.get("phase", "generate"),
                arch=kwargs.get("arch") or hardware_profile.get("name"),
                limit=args.context_limit,
                char_budget=args.context_char_budget,
            )

        result = run_codex_goal_search(
            problem,
            session,
            eval_fn,
            kernelbook_context_fn,
            native_manifest=skill_manifest,
            trace_recorder=trace_recorder,
            safety_max_evals=args.safety_max_evals,
            patience=args.patience,
            target_speedup=args.target_speedup,
            system_prompt=SYSTEM,
            kernelbook_root=kernelbook_root,
            run_id=args.run_id,
            hardware_profile=hardware_profile,
            progress_fn=lambda event, problem_name=name: print(
                f"  [{problem_name}] {event['event']} "
                f"idx={event.get('idx')} phase={event.get('phase')} "
                f"strict={event.get('strict_pass')} speedup={event.get('speedup')} "
                f"failure={event.get('failure_category')}",
                flush=True,
            ),
        )

        (transcripts_dir / f"{name}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with (out_dir / "results.jsonl").open("a") as f:
            f.write(json.dumps({"name": name, "best": result["best"], "stop_reason": result["stop_reason"]}, sort_keys=True) + "\n")
        print(f"  stop_reason: {result['stop_reason']}", flush=True)
        print(f"  best: {result['best']}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
