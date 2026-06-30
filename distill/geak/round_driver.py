# distill/geak/round_driver.py
"""Round-based BSP scheduler. Per round: generate one candidate for every open
problem (locally, all generation finishes before any ship), commit the batch over
the relay, wait for the result manifest, apply verdicts, advance. Strict 1:1
task_id alignment via track_db. See the design spec for the protocol."""
import json
import os
import time

from geak import track_db, relay_batch
from geak.geak_loop import (generate_candidate, apply_candidate, _empty_best,
                            _initial_messages)


def task_id_for(problem_id, round_k, retry=0):
    base = f"{problem_id}#r{round_k}"
    return base if retry == 0 else f"{base}.{retry}"


def _state_path(ctx, problem_id):
    os.makedirs(ctx["state_dir"], exist_ok=True)
    return os.path.join(ctx["state_dir"], f"{problem_id}.json")


def _load_state(ctx, problem_id):
    path = _state_path(ctx, problem_id)
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        prob = ctx["problems"][problem_id]
        return {"messages": _initial_messages(prob, ctx["retrieve_fn"], ctx["system"]),
                "best": _empty_best(), "first_correct": None, "pending_cand": None}


def _save_state(ctx, problem_id, state):
    path = _state_path(ctx, problem_id)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(state, fh)
    os.replace(tmp, path)


def _advance(ctx, problem_id, state, cand, ev, round_k):
    out = apply_candidate(state, cand, ev, ctx["goal"], round_index=round_k)
    state["pending_cand"] = None
    _save_state(ctx, problem_id, state)
    if out["solved"]:
        track_db.mark_solved(ctx["db"], problem_id, ev.get("speedup"), cand.get("code"))
    return out


def generate_and_commit_round(ctx, round_k):
    db = ctx["db"]
    for pid, prob in ctx["problems"].items():
        track_db.upsert_problem(db, pid, prob.get("name", pid), _state_path(ctx, pid))
    open_probs = track_db.open_problems(db)
    batch, local_applied = [], []
    for op in open_probs:
        pid = op["problem_id"]
        prob = ctx["problems"][pid]
        state = _load_state(ctx, pid)
        cand = generate_candidate(state["messages"], ctx["ask_fn"])
        state["pending_cand"] = cand
        _save_state(ctx, pid, state)
        if cand["ev_local"] is not None:
            _advance(ctx, pid, state, cand, cand["ev_local"], round_k)   # no ship
            local_applied.append(pid)
        else:
            batch.append({"task_id": task_id_for(pid, round_k), "problem_id": pid,
                          "reference_code": prob["reference_code"], "kernel_code": cand["code"],
                          "entry_point": prob.get("entry_point", "Model"),
                          "backend": "triton", "reference_backend": "pytorch"})
    if not batch:
        return {"batch_id": None, "manifest": None, "local_applied": local_applied}
    batch_id = f"r{round_k}"
    track_db.create_batch(db, batch_id, round_k, batch)
    manifest = relay_batch.commit_batch(ctx["relay"], db, batch_id, round_k, batch,
                                        host_id=ctx.get("host_id", ""),
                                        server_id=ctx.get("server_id", ""))
    return {"batch_id": batch_id, "manifest": manifest, "local_applied": local_applied}


def collect_and_apply_round(ctx, round_k, batch_id, round_timeout=1800.0, poll=5.0):
    """Drain this batch's results, orphan-safe.

    A result_ctrl manifest only signals "some batch's results fully landed"
    (manifest-LAST guarantee). A link reset during a PRIOR round's result push can
    leave stale or duplicate orphan results on the FIFO, so we do NOT trust the
    manifest's count: when a manifest is present we drain ALL currently-queued
    results, apply only those whose task_id belongs to THIS batch (idempotent), and
    discard everything else (prior-round orphans, re-push duplicates). The single-
    batch-in-flight invariant guarantees no FUTURE batch's results can be present
    yet, so draining everything is safe and self-healing.
    """
    db = ctx["db"]
    relay = ctx["relay"]
    host_id = ctx.get("host_id", "")
    rc, rq = relay_batch.q("result_ctrl", host_id), relay_batch.q("result_queue", host_id)
    expected = {t["task_id"] for t in track_db.unverified_tasks(db, batch_id)}
    deadline = time.time() + round_timeout
    verified = 0
    discrepancy = []
    while expected and time.time() < deadline:
        if relay.stats().get(rc, 0) == 0:
            if poll:
                time.sleep(min(poll, max(0.0, deadline - time.time())))
            continue
        # Discard all ctrl manifests (barriers only; their count is not trusted).
        while relay.dequeue(rc) is not None:
            pass
        # Drain every result currently queued; apply ours, discard orphans/dupes.
        while True:
            item = relay.dequeue(rq)
            if item is None:
                break
            tid = item.get("task_id")
            if tid in expected:
                if track_db.apply_verdict(db, tid, item):
                    verified += 1
                    pid = tid.split("#", 1)[0]
                    state = _load_state(ctx, pid)
                    cand = state.get("pending_cand") or {"code": None, "text": None}
                    _advance(ctx, pid, state, cand, item, round_k)
                expected.discard(tid)
            else:
                discrepancy.append(tid)
    lost = sorted(expected)
    for tid in lost:
        track_db.mark_lost(db, tid)
    return {"verified": verified, "lost": lost, "discrepancy": discrepancy}


def run_round_batch(ctx, max_rounds=5, round_timeout=1800.0, poll=5.0):
    rounds = 0
    total_lost, total_discrepancy = [], []
    # Register all problems up front so the open-problems guard below sees them on
    # round 0. (generate_and_commit_round also upserts, but the guard runs first, so
    # without this seed a fresh DB has no open problems and the loop breaks at once.)
    for pid, prob in ctx["problems"].items():
        track_db.upsert_problem(ctx["db"], pid, prob.get("name", pid), _state_path(ctx, pid))
    for k in range(max_rounds):
        if not track_db.open_problems(ctx["db"]):
            break
        rounds = k + 1
        out = generate_and_commit_round(ctx, k)
        if out["batch_id"] is not None:
            res = collect_and_apply_round(ctx, k, out["batch_id"],
                                          round_timeout=round_timeout, poll=poll)
            total_lost.extend(res["lost"])
            total_discrepancy.extend(res["discrepancy"])
    solved = [r["problem_id"] for r in ctx["db"].execute(
        "SELECT problem_id FROM problems WHERE status='solved' ORDER BY problem_id")]
    open_ = [p["problem_id"] for p in track_db.open_problems(ctx["db"])]
    return {"solved": solved, "open": open_, "rounds": rounds,
            "lost": total_lost, "discrepancy": total_discrepancy}
