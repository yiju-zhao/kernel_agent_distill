"""Batch framing on top of the HTTPS relay. The manifest (written LAST to the
control queue) is simultaneously the readiness flag, the batch barrier, and the
1:1 alignment record. See docs/superpowers/specs/2026-06-22-relay-batch-bsp-pipeline-design.md.
"""
from geak import track_db

CODE_QUEUE = "code_queue"
CODE_CTRL = "code_ctrl"
RESULT_QUEUE = "result_queue"
RESULT_CTRL = "result_ctrl"


def commit_batch(relay, db, batch_id, round_k, tasks):
    for t in tasks:
        relay.enqueue(CODE_QUEUE, t)
        track_db.mark_enqueued(db, t["task_id"])
    manifest = {"batch_id": batch_id, "round": round_k, "count": len(tasks),
                "task_ids": [t["task_id"] for t in tasks], "kind": "code"}
    relay.enqueue(CODE_CTRL, manifest)   # LAST: presence == all tasks already enqueued
    track_db.mark_committed(db, batch_id)
    return manifest


def results_ready(relay):
    return relay.stats().get(RESULT_CTRL, 0) > 0


def drain_results(relay, wait=25):
    manifest = relay.dequeue(RESULT_CTRL)
    if manifest is None:
        return None
    results = []
    for _ in range(int(manifest["count"])):
        item = relay.dequeue(RESULT_QUEUE, wait=wait)
        if item is None:
            break
        results.append(item)
    return {"manifest": manifest, "results": results}


def reset_relay_batch(relay):
    """Drain the code side to empty — the safe reset primitive (relies on the
    single-batch-in-flight invariant, so nothing else can be on these queues)."""
    drained = 0
    for q in (CODE_CTRL, CODE_QUEUE):
        while relay.dequeue(q) is not None:
            drained += 1
    return drained
