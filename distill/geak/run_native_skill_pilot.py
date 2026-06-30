"""Run a small native-skill + claude-tap teacher pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geak.kernelbook.context import build_external_skill_context
from geak.kernelbook.external_skill_ingest import ingest_external_skill_source
from geak.native_skill_runner import (
    make_claude_tap_live_ask,
    native_skill_manifest,
    run_native_skill_teacher,
)
from geak.run_set import SYSTEM, make_eval_fn
from geak.tracing import TraceRecorder


EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
DEFAULT_TAP_BIN = REPO / ".tools" / "claude-tap-venv" / "bin" / "claude-tap"
DEFAULT_SKILLS = (
    "kernel-generator",
    "kernel-verifier",
    "latency-optimizer",
    "kernel-splitter",
    "kernel-designer",
    "op-task-extractor",
    "triton-ascend-conv",
)


def _path(value, base=EXP):
    path = Path(value)
    return path if path.is_absolute() else base / path


def _load_problems(path, limit):
    if limit <= 0:
        return []

    rows = []
    with Path(path).open() as f:
        for line in f:
            if len(rows) >= limit:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _teacher_args(args):
    if args.teacher_args_json:
        parsed = json.loads(args.teacher_args_json)
        if not isinstance(parsed, list):
            raise SystemExit("--teacher-args-json must be a JSON list")
        return [str(item) for item in parsed]
    if args.teacher_arg:
        return args.teacher_arg
    return ["-p", "{prompt}"]


def _op_signature(problem):
    ops = problem.get("op_signature")
    if isinstance(ops, list) and ops:
        return ops
    text = (problem.get("prompt_text") or "") + "\n" + (problem.get("reference_code") or "")
    lowered = text.lower()
    if "conv" in lowered:
        return ["conv2d"]
    if "linear" in lowered or "matmul" in lowered or "gemm" in lowered:
        return ["matmul"]
    if "softmax" in lowered or "sum" in lowered or "mean" in lowered:
        return ["reduce"]
    return []


def add_args(parser):
    parser.add_argument("--problems", default=str(EXP / "problems" / "problems_npu_conv.jsonl"))
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--out-dir", default=str(EXP / "results" / "native_skill_tap_pilot"))
    parser.add_argument("--trace-root", default=None)
    parser.add_argument("--run-id", default="native_skill_tap_pilot")
    parser.add_argument("--kernelbook-root", default=None)
    parser.add_argument("--external-source-root")
    parser.add_argument("--source-name", default="ascendopgenagent_triton")
    parser.add_argument("--source-commit", default="unknown")
    parser.add_argument("--source-url", default="")
    parser.add_argument("--license", default="Apache-2.0")
    parser.add_argument("--native-skill", action="append", default=[])
    parser.add_argument("--tap-bin", default=str(DEFAULT_TAP_BIN if DEFAULT_TAP_BIN.exists() else "claude-tap"))
    parser.add_argument("--tap-client", default="claude")
    parser.add_argument("--teacher-arg", action="append", default=[])
    parser.add_argument("--teacher-args-json")
    parser.add_argument("--tap-timeout-seconds", type=int, default=3600)
    parser.add_argument("--max-iters", type=int, default=1)
    parser.add_argument("--context-limit", type=int, default=3)
    parser.add_argument("--context-char-budget", type=int, default=1200)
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
            f"[native-pilot] ingested external skills: "
            f"source={manifest['source_name']} commit={manifest['source_commit']} "
            f"file_count={manifest['file_count']} searchable_count={manifest['searchable_count']}",
            flush=True,
        )

    enabled_skills = args.native_skill or list(DEFAULT_SKILLS)
    skill_manifest = native_skill_manifest(
        args.source_name,
        args.source_commit,
        enabled_skills,
        runtime=args.tap_client,
        source_url=args.source_url,
    )

    ask_fn = make_claude_tap_live_ask(
        tap_bin=args.tap_bin,
        client=args.tap_client,
        client_args=_teacher_args(args),
        trace_root=tap_runs_root,
        timeout_seconds=args.tap_timeout_seconds,
    )
    eval_fn = make_eval_fn()
    problems = _load_problems(problems_path, args.limit)
    trace_recorder = TraceRecorder(
        root=trace_root,
        run_id=args.run_id,
        teacher_backend=f"{args.tap_client}+native-skill+claude-tap",
        skill_version=f"{args.source_name}@{args.source_commit}",
        problem_set=problems_path.name,
        goal="native_skill_tap",
        max_rounds=args.max_iters,
        sandbox={"backend": os.environ.get("EVAL_BACKEND", "local_gpu")},
    )
    trace_recorder.write_manifest()

    print(
        f"[native-pilot] problems={problems_path} limit={len(problems)} "
        f"out={out_dir} trace_root={trace_root} kernelbook={kernelbook_root}",
        flush=True,
    )
    print(f"[native-pilot] tap_bin={args.tap_bin} tap_client={args.tap_client}", flush=True)

    for problem in problems:
        name = problem["name"]
        print(f"=== {name} ===", flush=True)

        problem = dict(problem)
        problem.setdefault("op_signature", _op_signature(problem))

        def kernelbook_context_fn(**kwargs):
            return build_external_skill_context(
                kernelbook_root,
                op_signature=kwargs.get("op_signature") or problem.get("op_signature", []),
                failure=kwargs.get("failure"),
                phase=kwargs.get("phase", "generate"),
                limit=args.context_limit,
                char_budget=args.context_char_budget,
            )

        result = run_native_skill_teacher(
            problem,
            ask_fn,
            eval_fn,
            kernelbook_context_fn,
            native_manifest=skill_manifest,
            trace_recorder=trace_recorder,
            tap_trace_path=ask_fn.tap_trace_path,
            max_iters=args.max_iters,
            system_prompt=SYSTEM,
        )

        (transcripts_dir / f"{name}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with (out_dir / "results.jsonl").open("a") as f:
            f.write(json.dumps({"name": name, "best": result["best"]}, sort_keys=True) + "\n")
        print(f"  best: {result['best']}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
