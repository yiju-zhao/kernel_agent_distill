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
                            _is_strict_solved, _initial_messages)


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
    manifest = relay_batch.commit_batch(ctx["relay"], db, batch_id, round_k, batch)
    return {"batch_id": batch_id, "manifest": manifest, "local_applied": local_applied}


def collect_and_apply_round(ctx, round_k, batch_id, round_timeout=1800.0, poll=5.0):
    db = ctx["db"]
    deadline = time.time() + round_timeout
    drained = None
    while True:
        if relay_batch.results_ready(ctx["relay"]):
            drained = relay_batch.drain_results(ctx["relay"])
            if drained is not None:
                break
        if time.time() >= deadline:
            break
        if poll:
            time.sleep(min(poll, max(0.0, deadline - time.time())))
    verified = 0
    if drained is not None:
        for item in drained["results"]:
            tid = item.get("task_id")
            if track_db.apply_verdict(db, tid, item):
                verified += 1
                pid = tid.split("#", 1)[0]
                state = _load_state(ctx, pid)
                cand = state.get("pending_cand") or {"code": None, "text": None}
                _advance(ctx, pid, state, cand, item, round_k)
    lost = [t["task_id"] for t in track_db.unverified_tasks(db, batch_id)]
    for tid in lost:
        track_db.mark_lost(db, tid)
    return {"verified": verified, "lost": lost}


def run_round_batch(ctx, max_rounds=5, round_timeout=1800.0, poll=5.0):
    rounds = 0
    for k in range(max_rounds):
        if not track_db.open_problems(ctx["db"]):
            break
        rounds = k + 1
        out = generate_and_commit_round(ctx, k)
        if out["batch_id"] is not None:
            collect_and_apply_round(ctx, k, out["batch_id"],
                                    round_timeout=round_timeout, poll=poll)
    solved = [r["problem_id"] for r in ctx["db"].execute(
        "SELECT problem_id FROM problems WHERE status='solved' ORDER BY problem_id")]
    open_ = [p["problem_id"] for p in track_db.open_problems(ctx["db"])]
    return {"solved": solved, "open": open_, "rounds": rounds}
