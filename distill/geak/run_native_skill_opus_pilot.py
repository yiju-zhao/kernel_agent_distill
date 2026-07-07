"""Run native-skill + KernelBook teacher loop through the local Opus server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import opus_client
from geak.kernelbook.context import build_external_skill_context
from geak.kernelbook.external_skill_ingest import ingest_external_skill_source
from geak.native_skill_runner import native_skill_manifest, run_native_skill_teacher
from geak.run_native_skill_pilot import DEFAULT_SKILLS, _load_problems, _op_signature, _path
from geak.run_set import SYSTEM, make_eval_fn
from geak.tracing import TraceRecorder


EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parent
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


def _make_ask_fn(args):
    opus_client.OPUS_URL = args.opus_url

    def _ask(messages):
        return opus_client.ask_opus(
            messages,
            model=args.opus_model,
            inactivity_timeout=args.opus_inactivity_timeout,
            hard_cap=args.opus_hard_cap,
            retries=args.opus_retries,
        )

    return _ask


def add_args(parser):
    parser.add_argument("--problems", default=str(EXP / "problems" / "problems_npu_conv.jsonl"))
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--out-dir", default=str(EXP / "results" / "native_skill_opus_pilot"))
    parser.add_argument("--trace-root", default=None)
    parser.add_argument("--run-id", default="native_skill_opus_pilot")
    parser.add_argument("--kernelbook-root", default=None)
    parser.add_argument("--external-source-root", default=str(DEFAULT_EXTERNAL_SOURCE_ROOT))
    parser.add_argument("--source-name", default="ascendopgenagent_triton")
    parser.add_argument("--source-commit", default=DEFAULT_SOURCE_COMMIT)
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL)
    parser.add_argument("--license", default="Apache-2.0")
    parser.add_argument("--native-skill", action="append", default=[])
    parser.add_argument("--opus-url", default=os.environ.get("OPUS_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--opus-model", default=os.environ.get("OPUS_MODEL", "opus"))
    parser.add_argument("--opus-inactivity-timeout", type=int, default=600)
    parser.add_argument("--opus-hard-cap", type=int, default=3600)
    parser.add_argument("--opus-retries", type=int, default=0)
    parser.add_argument("--max-iters", type=int, default=5)
    parser.add_argument("--skip-done", action="store_true")
    parser.add_argument("--context-limit", type=int, default=4)
    parser.add_argument("--context-char-budget", type=int, default=2200)
    parser.add_argument("--hardware-name", default=os.environ.get("NPU_HARDWARE", "Ascend910_9362"))
    parser.add_argument("--hardware-backend", default="ascend")
    parser.add_argument("--hardware-dsl", default="triton_ascend")
    parser.add_argument("--hardware-grid-limit", type=int, default=65535)
    parser.add_argument("--hardware-note", action="append", default=[])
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
            f"[native-opus] ingested external skills: "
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
        runtime="opus-server",
        source_url=args.source_url,
    )

    eval_fn = make_eval_fn()
    if os.environ.get("LOCAL_PRECHECK") == "1":
        from geak.local_precheck import make_local_gated_eval, local_correctness_safe
        force_vector = os.environ.get("FORCE_VECTOR_CONV") == "1"
        eval_fn = make_local_gated_eval(eval_fn, checker=local_correctness_safe, force_vector=force_vector)
        print("[native-opus] LOCAL_PRECHECK on: GB10 gate — logic-wrong kernels get "
              f"localized feedback and skip the Ascend eval (force_vector={force_vector})", flush=True)
    ask_fn = _make_ask_fn(args)
    problems = _load_problems(problems_path, args.limit)
    trace_recorder = TraceRecorder(
        root=trace_root,
        run_id=args.run_id,
        teacher_backend=f"opus-server/{args.opus_model}+native-skill",
        skill_version=f"{args.source_name}@{args.source_commit}",
        problem_set=problems_path.name,
        goal="native_skill_opus_performance",
        max_rounds=args.max_iters,
        sandbox={"backend": os.environ.get("EVAL_BACKEND", "local_gpu"), "hardware_profile": hardware_profile},
    )
    trace_recorder.write_manifest()

    print(
        f"[native-opus] problems={problems_path} limit={len(problems)} "
        f"out={out_dir} trace_root={trace_root} kernelbook={kernelbook_root}",
        flush=True,
    )
    print(
        f"[native-opus] opus_url={args.opus_url} opus_model={args.opus_model} "
        f"max_iters={args.max_iters}",
        flush=True,
    )
    done = set()
    if args.skip_done:
        done = {path.stem for path in transcripts_dir.glob("*.json")}
        print(f"[native-opus] skip_done enabled, done={len(done)}", flush=True)

    for problem in problems:
        name = problem["name"]
        if name in done:
            print(f"=== {name} === (skip: done)", flush=True)
            continue
        print(f"=== {name} ===", flush=True)

        problem = dict(problem)
        problem.setdefault("op_signature", _op_signature(problem))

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

        result = run_native_skill_teacher(
            problem,
            ask_fn,
            eval_fn,
            kernelbook_context_fn,
            native_manifest=skill_manifest,
            trace_recorder=trace_recorder,
            max_iters=args.max_iters,
            system_prompt=SYSTEM,
            kernelbook_root=kernelbook_root,
            run_id=args.run_id,
            hardware_profile=hardware_profile,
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
