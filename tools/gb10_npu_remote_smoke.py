#!/usr/bin/env python3
"""GB10-side smoke test for the NPU remote eval relay.

Run from the repo root on GB10:

    export PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
    export RELAY_URL=https://47.76.103.20
    export RELAY_TOKEN=<token>
    $PY tools/gb10_npu_remote_smoke.py

Prereq: the China-side npu_verify_worker.py is running and can reach the relay.
This test intentionally submits a decoy ModelNew(Model) kernel. The expected
success condition is receiving any verdict for our task_id, not passing AST.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time


REPO = Path(__file__).resolve().parents[1]


def _add_import_paths(repo: Path) -> None:
    for p in (repo / "cluster" / "queue-relay", repo / "distill"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def _load_problem(path: Path, index: int) -> dict:
    with path.open() as fh:
        for i, line in enumerate(fh):
            if i == index:
                return json.loads(line)
    raise SystemExit(f"problem index {index} not found in {path}")


def _verdict_summary(item: dict) -> dict:
    keys = [
        "task_id",
        "compiled",
        "correct",
        "ast_compliant",
        "decoy_kernel",
        "speedup",
        "error_message",
    ]
    return {k: item.get(k) for k in keys}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=str(REPO))
    parser.add_argument("--problems", default="distill/problems/problems_npu_conv.jsonl")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--status-every", type=float, default=15.0)
    parser.add_argument("--task-id")
    parser.add_argument("--dump-raw", action="store_true")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    _add_import_paths(repo)

    from relay_client import Relay

    relay_url = os.environ.get("RELAY_URL", "https://47.76.103.20")
    relay_token = os.environ.get("RELAY_TOKEN")
    if not relay_token:
        raise SystemExit("RELAY_TOKEN is not set")

    if os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"):
        print("[gb10-smoke] proxy env is set, but this script ignores it on GB10")

    relay = Relay(relay_url, relay_token, proxy=None)
    print(f"[gb10-smoke] relay={relay_url}")
    print(f"[gb10-smoke] health={json.dumps(relay.health(), sort_keys=True)}")
    print(f"[gb10-smoke] stats_before={json.dumps(relay.stats(), sort_keys=True)}")

    problems_path = Path(args.problems)
    if not problems_path.is_absolute():
        problems_path = repo / problems_path
    problem = _load_problem(problems_path, args.index)
    task_id = args.task_id or f"gb10_smoke_{problem['name']}_{int(time.time())}"

    # This should compile and be correct, but be flagged as decoy / not AST-compliant.
    kernel_code = problem["reference_code"] + "\n\nclass ModelNew(Model):\n    pass\n"
    task = {
        "task_id": task_id,
        "reference_code": problem["reference_code"],
        "kernel_code": kernel_code,
        "entry_point": problem.get("entry_point", "Model"),
        "backend": "triton",
        "reference_backend": "pytorch",
    }

    print(f"[gb10-smoke] enqueue task_id={task_id} problem={problem['name']}")
    relay.enqueue("code_queue", task)

    deadline = time.time() + args.timeout
    next_status = time.time() + args.status_every
    nonmatching = 0

    while True:
        item = relay.dequeue("result_queue")
        if item is not None:
            if item.get("task_id") == task_id:
                print("[gb10-smoke] got verdict")
                print(json.dumps(_verdict_summary(item), indent=2, sort_keys=True))
                if args.dump_raw:
                    print("[gb10-smoke] raw verdict:")
                    print(json.dumps(item, indent=2, sort_keys=True))
                print(f"[gb10-smoke] stats_after={json.dumps(relay.stats(), sort_keys=True)}")
                return 0
            nonmatching += 1
            relay.enqueue("result_queue", item)

        now = time.time()
        if now >= deadline:
            print(f"[gb10-smoke] timed out after {args.timeout:.0f}s waiting for {task_id}")
            print(f"[gb10-smoke] stats_timeout={json.dumps(relay.stats(), sort_keys=True)}")
            return 2

        if now >= next_status:
            print(
                "[gb10-smoke] waiting "
                f"elapsed={args.timeout - (deadline - now):.0f}s "
                f"stats={json.dumps(relay.stats(), sort_keys=True)} "
                f"nonmatching_results_seen={nonmatching}",
                flush=True,
            )
            next_status = now + args.status_every

        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
