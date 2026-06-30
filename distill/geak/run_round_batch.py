# distill/geak/run_round_batch.py
"""CLI for the round-based batch pipeline. Builds the scheduler context from a
problems jsonl + the relay env, then runs run_round_batch. Resumable: the SQLite
DB + per-problem state files persist across restarts.

  EVAL is REMOTE-only here (the whole point). GB10 env:
    RELAY_URL=https://47.76.103.20  RELAY_TOKEN=<token>
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import track_db, round_driver
from geak.rag import retrieve

HERE = os.path.dirname(os.path.abspath(__file__))
_RELAY_DIR = "/home/yubaifeng/e84381970/drkernel-lab/cluster/queue-relay"

SYSTEM = (  # reuse the strict Triton-Ascend NPU prompt from run_set.py
    "You are an expert Triton-Ascend NPU kernel engineer. Output one complete runnable "
    "Python file in a single ```python block, last thing in your reply. The optimized module "
    "MUST be `class ModelNew` with the same signature plus get_inputs()/get_init_inputs(). "
    "Implement EVERY compute operator in real @triton.jit kernels."
)


def _ask_fn(messages):
    from opus_client import ask_opus
    return ask_opus(messages, inactivity_timeout=600, hard_cap=3600, retries=0)


def build_ctx(problems_path, db_path, relay, state_dir, system=SYSTEM,
              goal="correct", host_id="", server_id="", ask_fn=_ask_fn, retrieve_fn=retrieve):
    problems = {}
    with open(problems_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            pid = p.get("problem_id") or p["name"]
            p["problem_id"] = pid
            problems[pid] = p
    return {"db": track_db.connect(db_path), "relay": relay, "problems": problems,
            "ask_fn": ask_fn, "retrieve_fn": retrieve_fn, "system": system,
            "goal": goal, "state_dir": state_dir, "host_id": host_id,
            "server_id": server_id}


def _make_relay():
    if _RELAY_DIR not in sys.path:
        sys.path.insert(0, _RELAY_DIR)
    from relay_client import Relay
    return Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
                 proxy=os.environ.get("https_proxy"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--goal", default="correct", choices=["correct", "fast"])
    ap.add_argument("--host-id", default=os.environ.get("RELAY_HOST_ID", ""),
                    help="unique id for this generator; namespaces its relay queues "
                         "(empty = single-host legacy bare names)")
    ap.add_argument("--server-id", default=os.environ.get("RELAY_SERVER_ID", ""),
                    help="target CN verifier id; namespaces the code-side relay queues "
                         "as code_queue:{server}:{host} (empty = legacy single-server). "
                         "Requires --host-id when set.")
    ap.add_argument("--round-timeout", type=float, default=1800.0)
    args = ap.parse_args(argv)

    from geak.relay_batch import validate_host_id, validate_server_id
    validate_host_id(args.host_id)
    validate_server_id(args.server_id)
    if args.server_id and not args.host_id:
        ap.error("--server-id requires --host-id (set RELAY_HOST_ID too)")

    os.makedirs(args.out_dir, exist_ok=True)
    ctx = build_ctx(args.problems, os.path.join(args.out_dir, "track.db"),
                    _make_relay(), os.path.join(args.out_dir, "state"), goal=args.goal,
                    host_id=args.host_id, server_id=args.server_id)
    if args.limit:
        ctx["problems"] = dict(list(ctx["problems"].items())[:args.limit])
    summary = round_driver.run_round_batch(ctx, max_rounds=args.max_rounds,
                                           round_timeout=args.round_timeout)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
