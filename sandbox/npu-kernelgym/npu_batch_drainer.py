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
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from npu_verify_worker import (eval_on_sandbox, compact_result_item,
                               save_pending_result, flush_pending_results,
                               default_pending_dir, make_relay_from_env,
                               _iter_pending_paths)
from npu_verify.mapper import map_evaluation_result

INFLIGHT = os.path.join(HERE, ".npu_drainer_inflight.json")  # legacy single-host path: used ONLY by the drain_once wrapper; drain_all uses _inflight_path()

_HOST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _q(base, host_id):
    return base if not host_id else f"{base}:{host_id}"


def _code_q(base, server_id, host_id):
    if server_id:
        return f"{base}:{server_id}:{host_id}"
    if host_id:
        return f"{base}:{host_id}"
    return base


def _inflight_path(server_id, host_id):
    return os.path.join(HERE, f".npu_drainer_inflight.{server_id or 'default'}.{host_id or 'default'}.json")


_INFLIGHT_RE = re.compile(r"^\.npu_drainer_inflight\.([^.]+)\.([^.]+)\.json$")


def _inflight_hosts(server_id=""):
    """Hosts that have an inflight file under this server's tag (resume targets)."""
    want = server_id or "default"
    hosts = []
    try:
        names = os.listdir(HERE)
    except OSError:
        return hosts
    for name in names:
        m = _INFLIGHT_RE.match(name)
        if m and m.group(1) == want:
            tag = m.group(2)
            hosts.append("" if tag == "default" else tag)
    return hosts


def _flush_pending(relay, pending_dir):
    """Push leftover verdicts from a prior crash, each to ITS host's result_queue."""
    for path in _iter_pending_paths(pending_dir):
        with open(path) as fh:
            item = json.load(fh)
        relay.enqueue(_q("result_queue", item.get("host_id", "")), item)
        os.unlink(path)


def discover_pending_hosts(relay, server_id=""):
    """Hosts that currently have a complete batch waiting for THIS server.

    server_id == "" (legacy): bare code_ctrl (-> "") + one-segment code_ctrl:{host};
    two-segment names belong to a namespaced server and are ignored.
    server_id == "S1": only code_ctrl:S1:{host}.
    """
    hosts = set()
    for qname, n in relay.stats().items():
        if n <= 0:
            continue
        segs = qname.split(":")
        if server_id == "":
            if qname == "code_ctrl":
                hosts.add("")
            elif len(segs) == 2 and segs[0] == "code_ctrl" and _HOST_ID_RE.match(segs[1]):
                hosts.add(segs[1])
        else:
            if (len(segs) == 3 and segs[0] == "code_ctrl" and segs[1] == server_id
                    and _HOST_ID_RE.match(segs[2])):
                hosts.add(segs[2])
    return sorted(hosts)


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


def drain_host_once(relay, host_id="", server_id="", pending_dir=None, verify_fn=verify_task, inflight_path=None):
    pending_dir = pending_dir or default_pending_dir()
    inflight_path = inflight_path or _inflight_path(server_id, host_id)
    cq, cc = _code_q("code_queue", server_id, host_id), _code_q("code_ctrl", server_id, host_id)
    rq, rc = _q("result_queue", host_id), _q("result_ctrl", host_id)

    state = _load_inflight(inflight_path)
    if state is None:
        if relay.stats().get(cc, 0) == 0:
            return {"status": "idle", "host": host_id}
        manifest = relay.dequeue(cc)
        if manifest is None:                              # lost a duplicate-server_id race
            return {"status": "idle", "host": host_id}
        tasks = [t for t in (relay.dequeue(cq)
                             for _ in range(int(manifest["count"]))) if t is not None]
        _save_inflight(inflight_path, manifest, tasks)   # BEFORE verify (destructive dequeue)
    else:
        manifest, tasks = state["manifest"], state["tasks"]

    drained_ids = [t["task_id"] for t in tasks]
    discrepancy = _id_discrepancy(drained_ids, manifest.get("task_ids", []))
    # pending file is named by task_id only; cross-host safety relies on _flush_pending running FIRST (routing each leftover by its embedded host_id) before any drain
    for t in tasks:
        item = verify_fn(t)
        item["host_id"] = host_id                        # for host-routed flush
        item["server_id"] = server_id                    # provenance
        path = save_pending_result(pending_dir, item)
        relay.enqueue(rq, item)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    relay.enqueue(rc, {"batch_id": manifest.get("batch_id"), "count": len(tasks),
                       "task_ids": drained_ids, "kind": "result",
                       "discrepancy": discrepancy, "host_id": host_id,
                       "server_id": server_id})          # LAST
    _clear_inflight(inflight_path)
    return {"status": "drained", "host": host_id, "count": len(tasks), "discrepancy": discrepancy}


def drain_once(relay, pending_dir=None, verify_fn=verify_task, inflight_path=INFLIGHT):
    """Single-host/server (legacy) entry: flush then drain the bare-name channel."""
    pending_dir = pending_dir or default_pending_dir()
    _flush_pending(relay, pending_dir)
    out = drain_host_once(relay, "", "", pending_dir=pending_dir, verify_fn=verify_fn,
                          inflight_path=inflight_path)
    out.pop("host", None)
    return out


def drain_all(relay, server_id="", pending_dir=None, verify_fn=verify_task):
    """Cron entry for one CN server: flush leftovers, resume this server's inflight,
    then drain every host that addressed THIS server. Returns a per-host summary."""
    pending_dir = pending_dir or default_pending_dir()
    _flush_pending(relay, pending_dir)
    hosts = set(_inflight_hosts(server_id)) | set(discover_pending_hosts(relay, server_id))
    out = {}
    for host in sorted(hosts):
        out[host or "default"] = drain_host_once(relay, host, server_id,
                                                 pending_dir=pending_dir, verify_fn=verify_fn)
    return out or {"status": "idle"}


def main():
    relay = make_relay_from_env()
    server_id = os.environ.get("RELAY_SERVER_ID", "")
    if server_id and not _HOST_ID_RE.match(server_id):
        raise SystemExit(f"invalid RELAY_SERVER_ID {server_id!r}: must match [A-Za-z0-9_-]{{1,64}}")
    out = drain_all(relay, server_id=server_id)
    print(f"[npu-drainer] server={server_id or '<legacy>'} {out}", flush=True)


if __name__ == "__main__":
    main()
