"""Batch framing on top of the HTTPS relay. The manifest (written LAST to the
control queue) is simultaneously the readiness flag, the batch barrier, and the
1:1 alignment record. See docs/superpowers/specs/2026-06-22-relay-batch-bsp-pipeline-design.md.
"""
import re
from geak import track_db

_HOST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_host_id(host_id):
    """Empty host_id (legacy single-host) is allowed; otherwise enforce the charset."""
    if host_id and not _HOST_ID_RE.match(host_id):
        raise ValueError(f"invalid host_id {host_id!r}: must match [A-Za-z0-9_-]{{1,64}}")
    return host_id


def validate_server_id(server_id):
    """Empty server_id (legacy single-server) is allowed; otherwise enforce the charset."""
    if server_id and not _HOST_ID_RE.match(server_id):
        raise ValueError(f"invalid server_id {server_id!r}: must match [A-Za-z0-9_-]{{1,64}}")
    return server_id


def code_q(base, server_id, host_id):
    if server_id:                       # server-addressed (host_id required, validated by caller)
        return f"{base}:{server_id}:{host_id}"
    if host_id:                         # legacy single-segment, host-keyed
        return f"{base}:{host_id}"
    return base                         # full legacy bare name


def q(base, host_id):
    return base if not host_id else f"{base}:{host_id}"

CODE_QUEUE = "code_queue"
CODE_CTRL = "code_ctrl"
RESULT_QUEUE = "result_queue"
RESULT_CTRL = "result_ctrl"


def commit_batch(relay, db, batch_id, round_k, tasks, host_id="", server_id=""):
    validate_host_id(host_id)
    validate_server_id(server_id)
    if server_id and not host_id:
        raise ValueError("server_id requires a non-empty host_id (a server-addressed batch has an originating host)")
    for t in tasks:
        relay.enqueue(code_q(CODE_QUEUE, server_id, host_id), t)
        track_db.mark_enqueued(db, t["task_id"])
    manifest = {"batch_id": batch_id, "round": round_k, "count": len(tasks),
                "task_ids": [t["task_id"] for t in tasks], "kind": "code",
                "host_id": host_id, "server_id": server_id}
    relay.enqueue(code_q(CODE_CTRL, server_id, host_id), manifest)   # LAST: presence == all tasks already enqueued
    track_db.mark_committed(db, batch_id)
    return manifest


def results_ready(relay, host_id=""):
    return relay.stats().get(q(RESULT_CTRL, host_id), 0) > 0


def drain_results(relay, wait=25, host_id=""):
    manifest = relay.dequeue(q(RESULT_CTRL, host_id))
    if manifest is None:
        return None
    results = []
    for _ in range(int(manifest["count"])):
        item = relay.dequeue(q(RESULT_QUEUE, host_id), wait=wait)
        if item is None:
            break
        results.append(item)
    return {"manifest": manifest, "results": results}


def reset_relay_batch(relay, host_id="", server_id=""):
    """Drain this (server, host) code channel to empty — the per-channel reset primitive."""
    drained = 0
    for base in (CODE_CTRL, CODE_QUEUE):
        while relay.dequeue(code_q(base, server_id, host_id)) is not None:
            drained += 1
    return drained
