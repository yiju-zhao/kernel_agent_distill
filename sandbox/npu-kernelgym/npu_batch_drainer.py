#!/usr/bin/env python3
"""China-side drain-once-and-exit batch verifier.

Cron fires this every few minutes. It makes one cheap GET /stats; if a batch is
waiting (code_ctrl > 0) it drains the whole batch, verifies all on the local NPU
sandbox, pushes results + a result_ctrl manifest (LAST), and exits. Fully offline
between batches — the relay connection only lives for one drain.

Crash safety: drained tasks are written to an inflight file BEFORE verification
(the relay dequeue is destructive), and each verdict is saved to pending_dir
before it is pushed. A crash mid-verify is recovered on the next run.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from npu_verify_worker import (eval_on_sandbox, compact_result_item,
                               save_pending_result, flush_pending_results,
                               default_pending_dir, make_relay_from_env)
from npu_verify.mapper import map_evaluation_result

INFLIGHT = os.path.join(HERE, ".npu_drainer_inflight.json")


def verify_task(task, eval_fn=eval_on_sandbox):
    try:
        ev = eval_fn(task)
        verdict = map_evaluation_result(ev)
    except Exception as e:
        verdict = {"correct": False, "ast_compliant": None, "speedup": None,
                   "compiled": False, "decoy_kernel": None,
                   "error_message": f"sandbox error: {e}", "diff": None,
                   "ast_violations": None, "raw": None}
    out = compact_result_item({**verdict, "task_id": task.get("task_id"),
                               "batch_id": task.get("batch_id")})
    out["batch_id"] = task.get("batch_id")   # compact_result_item strips it; re-attach
    return out


def _id_discrepancy(drained_ids, manifest_ids):
    a, b = set(drained_ids), set(manifest_ids)
    if a == b:
        return None
    return {"missing": sorted(b - a), "extra": sorted(a - b)}


def _save_inflight(path, manifest, tasks):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"manifest": manifest, "tasks": tasks}, fh)
    os.replace(tmp, path)


def _load_inflight(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _clear_inflight(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def drain_once(relay, pending_dir=None, verify_fn=verify_task, inflight_path=INFLIGHT):
    pending_dir = pending_dir or default_pending_dir()
    flush_pending_results(relay, pending_dir)            # leftover verdicts from a prior crash

    state = _load_inflight(inflight_path)
    if state is None:
        if relay.stats().get("code_ctrl", 0) == 0:
            return {"status": "idle"}
        manifest = relay.dequeue("code_ctrl")
        tasks = [t for t in (relay.dequeue("code_queue")
                             for _ in range(int(manifest["count"]))) if t is not None]
        _save_inflight(inflight_path, manifest, tasks)   # BEFORE verify (destructive dequeue)
    else:
        manifest, tasks = state["manifest"], state["tasks"]

    drained_ids = [t["task_id"] for t in tasks]
    discrepancy = _id_discrepancy(drained_ids, manifest.get("task_ids", []))
    for t in tasks:
        item = verify_fn(t)
        path = save_pending_result(pending_dir, item)
        relay.enqueue("result_queue", item)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    relay.enqueue("result_ctrl", {"batch_id": manifest.get("batch_id"),
                                  "count": len(tasks), "task_ids": drained_ids,
                                  "kind": "result", "discrepancy": discrepancy})  # LAST
    _clear_inflight(inflight_path)
    return {"status": "drained", "count": len(tasks), "discrepancy": discrepancy}


def main():
    relay = make_relay_from_env()
    out = drain_once(relay)
    print(f"[npu-drainer] {out}", flush=True)


if __name__ == "__main__":
    main()
