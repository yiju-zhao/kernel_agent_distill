# Round-based batch (BSP) relay pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the GB10↔CN verification pipeline so the China link only has to survive minutes per round (not days): GB10 generates a whole round of kernels locally, ships them as one batch over the existing HTTPS relay, and a cron-triggered CN drainer verifies the batch in one short session and ships verdicts back — with strict 1:1 `task_id` alignment tracked in a SQLite DB.

**Architecture:** Round-based BSP. Per round, GB10 generates one candidate for every still-open problem, commits the batch to the relay (`code_queue` items + a `code_ctrl` manifest written *last*), then polls for the result manifest. CN's cron makes one cheap `GET /stats`; if a batch is waiting it drains it, verifies all, and pushes results + a `result_ctrl` manifest, then exits. A GB10 SQLite tracking DB is the source of truth for alignment, idempotent verdict application, and lost-task resubmission.

**Tech Stack:** Python 3.10 (stdlib only on the relay/CN client path), SQLite, pytest. The relay transport (`cluster/queue-relay/shim.py` + `relay_client.py`) and the CN verify machinery (`sandbox/npu-kernelgym/npu_verify_worker.py`, `npu_verify/mapper.py`) are reused.

## Global Constraints

- Python interpreter for all runs/tests: `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10` (call it `$PY`).
- Relay client and everything that runs on the **CN side** must be **stdlib-only** (no pip installs available there).
- Cross-site transport is the existing HTTPS relay **only** — never Redis/frp across the gateway (proven dead: `docs/distributed-inference-verification.md` §3/§6).
- **Manifest is written last** on both the code and result side; its presence means all items are already enqueued.
- **At most one batch in flight on the relay at a time** (BSP barrier = correctness invariant). GB10 never commits round *k+1* until round *k* is reconciled.
- `task_id = "{problem_id}#r{round}"`; recovery retries append `.{n}`. `batch_id = "r{round}"`; recovery `"r{round}.{n}"`.
- Verdict dict shape (the contract everywhere): keys `correct, ast_compliant, speedup, compiled, decoy_kernel, error_message, diff, ast_violations, raw` plus `task_id` (and `batch_id` on results).
- Strict pass = `correct AND ast_compliant` (mirrors `geak_loop._is_strict_solved`).
- New whitelisted relay queues: `code_ctrl`, `result_ctrl` (added to `ALLOWED_QUEUES`).
- Commit order rule: **DB write before relay write** (a crash after DB but before relay is recoverable).

---

# Phase 1 — Transport & verification batch protocol

Independently testable end-to-end (commit a batch → drain it → push results → reconcile), all in-process with a `FakeRelay` double. No GB10 generation logic touched.

### Task 1: Add control queues to the relay

**Files:**
- Modify: `cluster/queue-relay/shim.py:23` (the `ALLOWED_QUEUES` set)
- Test: `cluster/queue-relay/tests/test_shim_control_queues.py`

**Interfaces:**
- Consumes: existing `shim.enqueue`, `shim.qlen`, `shim.ALLOWED_QUEUES`.
- Produces: `code_ctrl` and `result_ctrl` accepted by `/enqueue`, `/dequeue`, `/stats`.

- [ ] **Step 1: Write the failing test**

```python
# cluster/queue-relay/tests/test_shim_control_queues.py
from tests.test_shim_server import load_shim  # reuse the loader

def test_control_queues_are_whitelisted():
    shim = load_shim()
    assert {"code_ctrl", "result_ctrl"} <= shim.ALLOWED_QUEUES

def test_control_queue_enqueue_dequeue_roundtrip(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    shim._db().close()
    shim.enqueue("code_ctrl", {"batch_id": "r0", "count": 2})
    assert shim.qlen("code_ctrl") == 1
    assert shim.dequeue("code_ctrl") == {"batch_id": "r0", "count": 2}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd cluster/queue-relay && $PY -m pytest tests/test_shim_control_queues.py -v`
Expected: FAIL on `test_control_queues_are_whitelisted` (set missing the new names).

- [ ] **Step 3: Make the change**

In `cluster/queue-relay/shim.py`, line 23:

```python
ALLOWED_QUEUES = {"code_queue", "result_queue", "code_ctrl", "result_ctrl"}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd cluster/queue-relay && $PY -m pytest tests/test_shim_control_queues.py tests/test_shim_server.py -v`
Expected: PASS (new file passes; existing shim tests still green).

- [ ] **Step 5: Commit**

```bash
git add cluster/queue-relay/shim.py cluster/queue-relay/tests/test_shim_control_queues.py
git commit -m "feat(relay): whitelist code_ctrl/result_ctrl control queues"
```

> **Deploy note (not a code step):** the running VPS relay must be redeployed for this to take effect — `bash cluster/queue-relay/deploy.sh`. Do this when the change is integrated, not per-commit.

---

### Task 2: GB10 tracking DB (`track_db.py`)

**Files:**
- Create: `distill/geak/track_db.py`
- Test: `distill/geak/tests/test_track_db.py`

**Interfaces:**
- Produces:
  - `connect(path) -> sqlite3.Connection` (row_factory=Row, schema applied)
  - `upsert_problem(c, problem_id, name, state_path=None)`
  - `open_problems(c) -> list[dict]`
  - `create_batch(c, batch_id, round_k, task_specs, now=None)` — `task_specs` items have `task_id, problem_id`
  - `mark_enqueued(c, task_id)`
  - `mark_committed(c, batch_id, now=None)`
  - `apply_verdict(c, task_id, verdict, now=None) -> int` (rowcount: 1 first time, 0 if already verified/unknown — the idempotency signal)
  - `unverified_tasks(c, batch_id) -> list[dict]`
  - `mark_lost(c, task_id)`
  - `mark_solved(c, problem_id, speedup, kernel, now=None)`

- [ ] **Step 1: Write the failing tests**

```python
# distill/geak/tests/test_track_db.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import track_db

def _db(tmp_path):
    return track_db.connect(str(tmp_path / "t.db"))

def test_open_problems_lists_only_open(tmp_path):
    c = _db(tmp_path)
    track_db.upsert_problem(c, "p1", "conv1")
    track_db.upsert_problem(c, "p2", "conv2")
    track_db.mark_solved(c, "p2", 1.5, "code")
    ids = [p["problem_id"] for p in track_db.open_problems(c)]
    assert ids == ["p1"]

def test_apply_verdict_is_idempotent(tmp_path):
    c = _db(tmp_path)
    track_db.create_batch(c, "r0", 0, [{"task_id": "p1#r0", "problem_id": "p1"}])
    v = {"correct": True, "ast_compliant": True, "speedup": 2.0}
    assert track_db.apply_verdict(c, "p1#r0", v) == 1   # applied
    assert track_db.apply_verdict(c, "p1#r0", v) == 0   # no-op second time

def test_apply_verdict_unknown_task_is_noop(tmp_path):
    c = _db(tmp_path)
    assert track_db.apply_verdict(c, "ghost#r0", {"correct": False}) == 0

def test_unverified_and_lost(tmp_path):
    c = _db(tmp_path)
    track_db.create_batch(c, "r0", 0, [
        {"task_id": "p1#r0", "problem_id": "p1"},
        {"task_id": "p2#r0", "problem_id": "p2"}])
    track_db.apply_verdict(c, "p1#r0", {"correct": True, "ast_compliant": True})
    unv = [t["task_id"] for t in track_db.unverified_tasks(c, "r0")]
    assert unv == ["p2#r0"]
    track_db.mark_lost(c, "p2#r0")
    assert [t["status"] for t in track_db.unverified_tasks(c, "r0")] == ["lost"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd distill && $PY -m pytest geak/tests/test_track_db.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'geak.track_db'`.

- [ ] **Step 3: Implement `track_db.py`**

```python
# distill/geak/track_db.py
"""SQLite tracking DB for the round-based batch relay pipeline.

Source of truth for task_id<->problem<->batch alignment, idempotent verdict
application, and lost-task detection. Small + queryable; the bulky GEAK
conversation lives in a per-problem state file referenced by problems.state_path.
"""
import json
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS problems(
  problem_id TEXT PRIMARY KEY, name TEXT, status TEXT DEFAULT 'open',
  round INTEGER DEFAULT 0, best_speedup REAL, best_kernel TEXT,
  state_path TEXT, solved_at REAL);
CREATE TABLE IF NOT EXISTS batches(
  batch_id TEXT PRIMARY KEY, round INTEGER, status TEXT DEFAULT 'building',
  n_tasks INTEGER, committed_at REAL, results_done_at REAL);
CREATE TABLE IF NOT EXISTS tasks(
  task_id TEXT PRIMARY KEY, batch_id TEXT, problem_id TEXT, round INTEGER,
  status TEXT DEFAULT 'submitted', verdict_json TEXT, enqueued INTEGER DEFAULT 0,
  submitted_at REAL, verified_at REAL);
"""


def connect(path):
    c = sqlite3.connect(path, timeout=30)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def _now(now):
    return time.time() if now is None else now


def upsert_problem(c, problem_id, name, state_path=None):
    c.execute("INSERT OR IGNORE INTO problems(problem_id, name, state_path) VALUES(?,?,?)",
              (problem_id, name, state_path))
    c.commit()


def open_problems(c):
    return [dict(r) for r in c.execute(
        "SELECT * FROM problems WHERE status='open' ORDER BY problem_id")]


def create_batch(c, batch_id, round_k, task_specs, now=None):
    now = _now(now)
    c.execute("INSERT OR REPLACE INTO batches(batch_id, round, status, n_tasks, committed_at) "
              "VALUES(?,?,?,?,?)", (batch_id, round_k, "building", len(task_specs), None))
    for t in task_specs:
        c.execute("INSERT OR REPLACE INTO tasks(task_id, batch_id, problem_id, round, status, "
                  "enqueued, submitted_at) VALUES(?,?,?,?, 'submitted', 0, ?)",
                  (t["task_id"], batch_id, t["problem_id"], round_k, now))
    c.commit()


def mark_enqueued(c, task_id):
    c.execute("UPDATE tasks SET enqueued=1 WHERE task_id=?", (task_id,))
    c.commit()


def mark_committed(c, batch_id, now=None):
    c.execute("UPDATE batches SET status='committed', committed_at=? WHERE batch_id=?",
              (_now(now), batch_id))
    c.commit()


def apply_verdict(c, task_id, verdict, now=None):
    cur = c.execute("UPDATE tasks SET status='verified', verdict_json=?, verified_at=? "
                    "WHERE task_id=? AND status!='verified'",
                    (json.dumps(verdict), _now(now), task_id))
    c.commit()
    return cur.rowcount


def unverified_tasks(c, batch_id):
    return [dict(r) for r in c.execute(
        "SELECT * FROM tasks WHERE batch_id=? AND status!='verified' ORDER BY task_id",
        (batch_id,))]


def mark_lost(c, task_id):
    c.execute("UPDATE tasks SET status='lost' WHERE task_id=? AND status!='verified'", (task_id,))
    c.commit()


def mark_solved(c, problem_id, speedup, kernel, now=None):
    c.execute("UPDATE problems SET status='solved', best_speedup=?, best_kernel=?, solved_at=? "
              "WHERE problem_id=?", (speedup, kernel, _now(now), problem_id))
    c.commit()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd distill && $PY -m pytest geak/tests/test_track_db.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add distill/geak/track_db.py distill/geak/tests/test_track_db.py
git commit -m "feat(geak): SQLite tracking DB for batch task alignment + idempotent verdicts"
```

---

### Task 3: Batch protocol client (`relay_batch.py`)

**Files:**
- Create: `distill/geak/relay_batch.py`
- Test: `distill/geak/tests/test_relay_batch.py`

**Interfaces:**
- Consumes: `track_db.mark_enqueued`, `track_db.mark_committed`; a `relay` object with `enqueue(queue, item)`, `dequeue(queue, wait=0) -> item|None`, `stats() -> dict` (the `relay_client.Relay` surface).
- Produces:
  - `commit_batch(relay, db, batch_id, round_k, tasks) -> manifest dict` (enqueues each task, marks enqueued, writes `code_ctrl` manifest last, marks batch committed)
  - `results_ready(relay) -> bool` (`stats()['result_ctrl'] > 0`)
  - `drain_results(relay, wait=25) -> {"manifest": dict, "results": list} | None`
  - `reset_relay_batch(relay) -> int` (drain `code_ctrl` + `code_queue` to empty; the recovery primitive; returns count drained)

- [ ] **Step 1: Write the failing tests**

```python
# distill/geak/tests/test_relay_batch.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import relay_batch, track_db


class FakeRelay:
    def __init__(self):
        self.q = {}
    def enqueue(self, queue, item):
        self.q.setdefault(queue, []).append(item)
        return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        items = self.q.get(queue, [])
        return items.pop(0) if items else None
    def stats(self):
        return {k: len(v) for k, v in self.q.items()}


def _tasks():
    return [{"task_id": "p1#r0", "problem_id": "p1", "kernel_code": "a"},
            {"task_id": "p2#r0", "problem_id": "p2", "kernel_code": "b"}]


def test_commit_writes_tasks_then_manifest_last(tmp_path):
    r = FakeRelay()
    c = track_db.connect(str(tmp_path / "t.db"))
    tasks = _tasks()
    track_db.create_batch(c, "r0", 0, tasks)
    m = relay_batch.commit_batch(r, c, "r0", 0, tasks)
    assert [t["task_id"] for t in r.q["code_queue"]] == ["p1#r0", "p2#r0"]
    assert m == r.q["code_ctrl"][0]
    assert m["count"] == 2 and m["task_ids"] == ["p1#r0", "p2#r0"] and m["kind"] == "code"
    # DB side effects: all enqueued + batch committed
    assert all(t["enqueued"] == 1 for t in c.execute("SELECT enqueued FROM tasks"))
    assert c.execute("SELECT status FROM batches WHERE batch_id='r0'").fetchone()[0] == "committed"


def test_results_ready_and_drain():
    r = FakeRelay()
    # simulate CN having pushed 2 results then the manifest last
    r.enqueue("result_queue", {"task_id": "p1#r0", "correct": True})
    r.enqueue("result_queue", {"task_id": "p2#r0", "correct": False})
    r.enqueue("result_ctrl", {"batch_id": "r0", "count": 2,
                              "task_ids": ["p1#r0", "p2#r0"], "kind": "result",
                              "discrepancy": None})
    assert relay_batch.results_ready(r) is True
    out = relay_batch.drain_results(r)
    assert out["manifest"]["count"] == 2
    assert [x["task_id"] for x in out["results"]] == ["p1#r0", "p2#r0"]
    assert relay_batch.results_ready(r) is False  # manifest consumed


def test_drain_results_none_when_no_manifest():
    assert relay_batch.drain_results(FakeRelay()) is None


def test_reset_drains_code_side():
    r = FakeRelay()
    r.enqueue("code_queue", {"task_id": "p1#r0"})
    r.enqueue("code_ctrl", {"batch_id": "r0"})
    assert relay_batch.reset_relay_batch(r) == 2
    assert r.stats().get("code_queue", 0) == 0 and r.stats().get("code_ctrl", 0) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd distill && $PY -m pytest geak/tests/test_relay_batch.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'geak.relay_batch'`.

- [ ] **Step 3: Implement `relay_batch.py`**

```python
# distill/geak/relay_batch.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd distill && $PY -m pytest geak/tests/test_relay_batch.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add distill/geak/relay_batch.py distill/geak/tests/test_relay_batch.py
git commit -m "feat(geak): batch framing client (commit/poll/drain/reset) over the relay"
```

---

### Task 4: CN drain-once entrypoint (`npu_batch_drainer.py`)

**Files:**
- Create: `sandbox/npu-kernelgym/npu_batch_drainer.py`
- Test: `sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer.py`

**Interfaces:**
- Consumes (imported from the existing worker, no duplication): `npu_verify_worker.eval_on_sandbox`, `compact_result_item`, `save_pending_result`, `flush_pending_results`, `default_pending_dir`; `npu_verify.mapper.map_evaluation_result`. Uses the same `relay` surface as Task 3.
- Produces:
  - `verify_task(task, eval_fn=eval_on_sandbox) -> result item dict` (mapped + compacted verdict tagged with `task_id`/`batch_id`)
  - `drain_once(relay, pending_dir=None, verify_fn=verify_task, inflight_path=INFLIGHT) -> {"status": "idle"|"drained", "count": int, "discrepancy": ...}`

**Behavior (the contract the tests pin):** `drain_once` (1) flushes any leftover `pending_dir` verdicts first; (2) if an inflight file exists, resumes from it (crash recovery) instead of reading a new batch; (3) else reads the `code_ctrl` manifest, drains exactly `count` from `code_queue`, writes the inflight file; (4) verifies each task (saving each verdict to `pending_dir`, enqueueing it to `result_queue`, unlinking the pending file); (5) writes the `result_ctrl` manifest LAST with `discrepancy = drained_ids△manifest_ids`; (6) clears the inflight file. If `code_ctrl` is empty and no inflight, returns `{"status": "idle"}` with near-zero work.

- [ ] **Step 1: Write the failing tests**

```python
# sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # sandbox/npu-kernelgym
sys.path.insert(0, ROOT)
import npu_batch_drainer as d


class FakeRelay:
    def __init__(self):
        self.q = {}
    def enqueue(self, queue, item):
        self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        items = self.q.get(queue, []); return items.pop(0) if items else None
    def stats(self):
        return {k: len(v) for k, v in self.q.items()}


def _fake_verify(task):
    return {"task_id": task["task_id"], "batch_id": task.get("batch_id"),
            "correct": task["task_id"].startswith("p1"), "ast_compliant": True}


def _seed_batch(r):
    r.enqueue("code_queue", {"task_id": "p1#r0", "batch_id": "r0", "kernel_code": "a"})
    r.enqueue("code_queue", {"task_id": "p2#r0", "batch_id": "r0", "kernel_code": "b"})
    r.enqueue("code_ctrl", {"batch_id": "r0", "count": 2,
                            "task_ids": ["p1#r0", "p2#r0"], "kind": "code"})


def test_idle_when_no_batch(tmp_path):
    r = FakeRelay()
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       inflight_path=str(tmp_path / "inflight.json"))
    assert out["status"] == "idle"
    assert r.stats().get("result_ctrl", 0) == 0


def test_drains_verifies_and_pushes_results(tmp_path):
    r = FakeRelay(); _seed_batch(r)
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       verify_fn=_fake_verify, inflight_path=str(tmp_path / "inflight.json"))
    assert out == {"status": "drained", "count": 2, "discrepancy": None}
    assert [x["task_id"] for x in r.q["result_queue"]] == ["p1#r0", "p2#r0"]
    m = r.q["result_ctrl"][0]
    assert m["count"] == 2 and m["task_ids"] == ["p1#r0", "p2#r0"] and m["kind"] == "result"
    assert r.stats().get("code_queue", 0) == 0      # fully drained
    assert not os.path.exists(str(tmp_path / "inflight.json"))   # cleared


def test_discrepancy_reported_when_ids_mismatch(tmp_path):
    r = FakeRelay()
    r.enqueue("code_queue", {"task_id": "p1#r0", "batch_id": "r0"})
    r.enqueue("code_ctrl", {"batch_id": "r0", "count": 1,
                            "task_ids": ["pX#r0"], "kind": "code"})  # manifest disagrees
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       verify_fn=_fake_verify, inflight_path=str(tmp_path / "inflight.json"))
    assert out["discrepancy"] is not None
    assert r.q["result_ctrl"][0]["discrepancy"] is not None


def test_resumes_from_inflight_after_crash(tmp_path):
    import json
    inflight = str(tmp_path / "inflight.json")
    with open(inflight, "w") as fh:
        json.dump({"manifest": {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]},
                   "tasks": [{"task_id": "p1#r0", "batch_id": "r0"}]}, fh)
    r = FakeRelay()   # nothing on code_queue — must come from inflight
    out = d.drain_once(r, pending_dir=str(tmp_path / "p"),
                       verify_fn=_fake_verify, inflight_path=inflight)
    assert out["status"] == "drained" and out["count"] == 1
    assert r.q["result_queue"][0]["task_id"] == "p1#r0"
    assert not os.path.exists(inflight)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd sandbox/npu-kernelgym && $PY -m pytest npu_verify/tests/test_batch_drainer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'npu_batch_drainer'`.

- [ ] **Step 3: Implement `npu_batch_drainer.py`**

```python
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
    return compact_result_item({**verdict, "task_id": task.get("task_id"),
                                "batch_id": task.get("batch_id")})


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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd sandbox/npu-kernelgym && $PY -m pytest npu_verify/tests/test_batch_drainer.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Run the existing CN worker tests to confirm no regression**

Run: `cd sandbox/npu-kernelgym && $PY -m pytest npu_verify/tests/ -v`
Expected: PASS (new + existing `test_worker_process_one.py`).

- [ ] **Step 6: Commit**

```bash
git add sandbox/npu-kernelgym/npu_batch_drainer.py sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer.py
git commit -m "feat(npu): drain-once-and-exit batch verifier with inflight crash recovery"
```

---

### Task 5: CN cron wrapper + runbook

**Files:**
- Create: `cluster/queue-relay/run_npu_drainer.sh`
- Modify: `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md` (append a "批量排空模式" section)
- Test: `cluster/queue-relay/tests/test_run_npu_drainer.py`

**Interfaces:**
- Consumes: `.relay.env` (RELAY_URL/RELAY_TOKEN), `npu_login_env.sh` (https_proxy), `npu_batch_drainer.py`.
- Produces: a `flock`-guarded one-shot wrapper safe to call from cron (no overlap; sources both env files; runs `npu_batch_drainer.py` once and exits).

- [ ] **Step 1: Write the failing test** (assert the wrapper has the non-negotiable safety properties)

```python
# cluster/queue-relay/tests/test_run_npu_drainer.py
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
WRAPPER = os.path.join(os.path.dirname(HERE), "run_npu_drainer.sh")

def _text():
    with open(WRAPPER) as fh:
        return fh.read()

def test_wrapper_exists_and_is_oneshot():
    assert os.path.exists(WRAPPER), "run_npu_drainer.sh must exist"
    t = _text()
    assert "flock" in t, "must use flock to prevent overlapping cron runs"
    assert "npu_batch_drainer.py" in t
    assert "set -euo pipefail" in t

def test_wrapper_sources_both_envs():
    t = _text()
    assert "npu_login_env.sh" in t   # https_proxy
    assert ".relay" in t             # RELAY_URL + RELAY_TOKEN
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd cluster/queue-relay && $PY -m pytest tests/test_run_npu_drainer.py -v`
Expected: FAIL (`run_npu_drainer.sh must exist`).

- [ ] **Step 3: Create `run_npu_drainer.sh`**

```bash
#!/usr/bin/env bash
# Cron-driven, drain-once-and-exit CN batch verifier. flock prevents overlap if a
# drain runs longer than the cron interval. Safe to call every few minutes.
#
#   * /3 * * * *  /home/.../cluster/queue-relay/run_npu_drainer.sh >> ~/eason/drainer.log 2>&1
set -euo pipefail

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
PY="${PY:-python3}"
LOCK="${NPU_DRAINER_LOCK:-/tmp/npu_drainer.lock}"

NPU_LOGIN_ENV="${NPU_LOGIN_ENV:-$HOME/w84449419/npu_login_env.sh}"
[[ -f "$NPU_LOGIN_ENV" ]] && source "$NPU_LOGIN_ENV"   # sets https_proxy
[[ -f "$RELAY_DIR/.relay.env" ]] && source "$RELAY_DIR/.relay.env"  # RELAY_URL + RELAY_TOKEN

if [[ -z "${RELAY_URL:-}" || -z "${RELAY_TOKEN:-}" ]]; then
  echo "[drainer] RELAY_URL/RELAY_TOKEN unset (source .relay.env)" >&2
  exit 2
fi

export PYTHONPATH="$SANDBOX_DIR:$RELAY_DIR${PYTHONPATH:+:$PYTHONPATH}"
export NPU_SANDBOX_URL RELAY_URL RELAY_TOKEN

# -n: exit immediately if another drain holds the lock (don't queue up cron runs)
exec flock -n "$LOCK" "$PY" "$SANDBOX_DIR/npu_batch_drainer.py"
```

- [ ] **Step 4: Make it executable and run the test**

Run: `chmod +x cluster/queue-relay/run_npu_drainer.sh && cd cluster/queue-relay && $PY -m pytest tests/test_run_npu_drainer.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Append the runbook section**

Add to `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md`:

```markdown
## 5. 批量排空模式(round-based batch / 推荐,链路不稳时)

不再常驻轮询。改为 cron 每 3 分钟跑一次 `npu_batch_drainer.py`:它做一次
`GET /stats`,若 `code_ctrl==0` 立即退出(几乎不占连接);若有整批在等,就把整批
取空、逐个 NPU 验证、把结果 + `result_ctrl` 清单(最后写)推回,然后退出。连接只在
一次排空期间存活(分钟级),不再需要长时间在线。

```bash
# crontab -e  (先确认 .relay.env 与 npu_login_env.sh 路径)
*/3 * * * * /home/.../drkernel-lab/cluster/queue-relay/run_npu_drainer.sh >> "$HOME/eason/drainer.log" 2>&1
```

`flock -n` 保证同一时刻只有一个排空在跑;崩溃后下一次 cron 会从 inflight 文件续跑
(已取出的任务不会丢)。手动跑一次:`bash run_npu_drainer.sh`。
```

- [ ] **Step 6: Commit**

```bash
git add cluster/queue-relay/run_npu_drainer.sh cluster/queue-relay/tests/test_run_npu_drainer.py cluster/queue-relay/CHINA_SERVER_RUNBOOK.md
git commit -m "feat(relay): cron flock wrapper + runbook for CN batch drainer"
```

---

# Phase 2 — GB10 round-driver (BSP scheduler)

Builds on Phase 1. Decomposes the per-problem GEAK inner loop so every open problem advances one generation step per round, then batches the evals.

### Task 6: Decompose the GEAK loop into generate + apply steps

**Files:**
- Modify: `distill/geak/geak_loop.py` (extract two functions from `_run_problem_goal`'s loop body; `_run_problem_goal` itself rewires to call them so behavior is unchanged)
- Test: `distill/geak/tests/test_geak_loop_steps.py`

**Interfaces:**
- Consumes (existing, unchanged): `extract_last_code_block`, `check_kernel_code`, `make_preflight_verdict`, `_is_strict_solved`, `_speed`, `_best_from`, `_goal_feedback`, `build_feedback`.
- Produces:
  - `generate_candidate(messages, ask_fn, preflight_fn=check_kernel_code) -> dict` with keys: `text` (assistant reply or None on ask error), `code` (extracted, may be None), `preflight` (dict), `ev_local` (a verdict dict if preflight failed or ask errored — meaning *no remote eval needed*; else None).
  - `apply_candidate(state, cand, ev, goal) -> dict` with keys `strict` (bool), `solved` (bool, True iff goal=="correct" and strict), `feedback_text` (str|None). Mutates `state` in place: appends to `state["messages"]` (assistant + feedback turns) and updates `state["best"]`, `state["first_correct"]`.
  - `state` shape: `{"messages": list, "best": dict (from _empty_best()), "first_correct": int|None}`.

- [ ] **Step 1: Write the failing tests**

```python
# distill/geak/tests/test_geak_loop_steps.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import geak_loop as gl

PASS_CODE = "```python\nclass ModelNew:\n    pass\n```"

def test_generate_candidate_extracts_code():
    cand = gl.generate_candidate([{"role": "user", "content": "go"}],
                                 ask_fn=lambda m: (PASS_CODE, None),
                                 preflight_fn=lambda code: {"status": "passed", "violations": []})
    assert "class ModelNew" in cand["code"]
    assert cand["ev_local"] is None   # preflight passed -> needs remote eval

def test_generate_candidate_preflight_fail_yields_local_verdict():
    cand = gl.generate_candidate([{"role": "user", "content": "go"}],
                                 ask_fn=lambda m: (PASS_CODE, None),
                                 preflight_fn=lambda code: {"status": "failed",
                                                            "violations": ["uses torch.relu"]})
    assert cand["ev_local"] is not None
    assert cand["ev_local"]["ast_compliant"] is False

def test_generate_candidate_ask_error_yields_local_verdict():
    def boom(m): raise RuntimeError("opus down")
    cand = gl.generate_candidate([{"role": "user", "content": "go"}], ask_fn=boom)
    assert cand["ev_local"] is not None
    assert cand["ev_local"]["failure_category"] == "ask_error"

def test_apply_candidate_marks_solved_on_strict_pass():
    state = {"messages": [{"role": "user", "content": "go"}],
             "best": gl._empty_best(), "first_correct": None}
    cand = {"text": PASS_CODE, "code": "class ModelNew: pass", "preflight": {"status": "passed"}}
    out = gl.apply_candidate(state, cand, {"correct": True, "ast_compliant": True,
                                           "speedup": 2.0}, goal="correct")
    assert out["strict"] is True and out["solved"] is True
    assert state["best"]["correct"] is True and state["best"]["speedup"] == 2.0

def test_apply_candidate_appends_feedback_on_failure():
    state = {"messages": [{"role": "user", "content": "go"}],
             "best": gl._empty_best(), "first_correct": None}
    cand = {"text": "bad attempt", "code": "x", "preflight": {"status": "passed"}}
    out = gl.apply_candidate(state, cand, {"correct": False, "ast_compliant": True,
                                           "error_message": "output mismatch"}, goal="correct")
    assert out["solved"] is False and out["feedback_text"]
    assert state["messages"][-1]["role"] == "user"      # feedback appended for next round
    assert state["messages"][-2]["role"] == "assistant"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd distill && $PY -m pytest geak/tests/test_geak_loop_steps.py -v`
Expected: FAIL with `AttributeError: module 'geak.geak_loop' has no attribute 'generate_candidate'`.

- [ ] **Step 3: Add the two functions to `geak_loop.py`** (insert after `_goal_feedback`, before `_run_problem_goal`)

```python
def generate_candidate(messages, ask_fn, preflight_fn=check_kernel_code):
    """One generation step (no remote eval). Returns the candidate; ev_local is set
    iff the verdict is decided locally (ask error or preflight failure), meaning the
    candidate should NOT be shipped for remote verification."""
    try:
        text, _ = ask_fn(messages)
    except Exception as e:
        return {"text": None, "code": None,
                "preflight": {"status": "passed", "violations": []},
                "ev_local": {"correct": False, "failure_category": "ask_error",
                             "ast_compliant": None, "error_message": str(e)}}
    code = extract_last_code_block(text)
    preflight = preflight_fn(code) if preflight_fn else {"status": "passed", "violations": []}
    ev_local = make_preflight_verdict(preflight) if preflight.get("status") == "failed" else None
    return {"text": text, "code": code, "preflight": preflight, "ev_local": ev_local}


def apply_candidate(state, cand, ev, goal):
    """Apply a verdict to per-problem state: update best, append feedback turns for
    the next round. Returns {strict, solved, feedback_text}. Mirrors the body of
    _run_problem_goal so behavior matches the legacy per-problem loop."""
    strict = _is_strict_solved(ev)
    if strict:
        if state["first_correct"] is None:
            state["first_correct"] = state["best"].get("round") or 0
        best = state["best"]
        if (not best.get("correct")) or (goal == "fast" and _speed(ev) > _speed(best)):
            state["best"] = _best_from(ev, cand.get("code"), best.get("round") or 0,
                                       state["first_correct"])
    solved = bool(strict and goal == "correct")
    feedback_text = None
    if not strict or goal == "fast":
        feedback_text = _goal_feedback(goal, ev, state["best"])
    if feedback_text is not None and cand.get("text") is not None:
        state["messages"].append({"role": "assistant", "content": cand["text"]})
        state["messages"].append({"role": "user", "content": feedback_text})
    return {"strict": strict, "solved": solved, "feedback_text": feedback_text}
```

- [ ] **Step 4: Run the new + existing geak_loop tests**

Run: `cd distill && $PY -m pytest geak/tests/test_geak_loop_steps.py geak/tests/ -k "loop or geak" -v`
Expected: PASS (new 5 tests; existing geak_loop tests unchanged — `_run_problem_goal` behavior is untouched since we only *added* functions).

- [ ] **Step 5: Commit**

```bash
git add distill/geak/geak_loop.py distill/geak/tests/test_geak_loop_steps.py
git commit -m "refactor(geak): extract generate_candidate/apply_candidate steps for BSP scheduling"
```

---

### Task 7: Round-driver BSP scheduler (`round_driver.py`)

**Files:**
- Create: `distill/geak/round_driver.py`
- Test: `distill/geak/tests/test_round_driver.py`

**Interfaces:**
- Consumes: `track_db.*`, `relay_batch.*`, `geak_loop.generate_candidate`, `geak_loop.apply_candidate`, `geak_loop._empty_best`, `geak_loop._is_strict_solved`. A `relay` (FakeRelay surface). Per-problem state files via `state_dir`.
- Produces:
  - `task_id_for(problem_id, round_k, retry=0) -> str`
  - `generate_and_commit_round(ctx, round_k) -> {"batch_id": str|None, "manifest": dict|None, "local_applied": [problem_id...]}` — generates one candidate for each open problem (locally), applies preflight/ask-error verdicts immediately, ships the rest as one batch.
  - `collect_and_apply_round(ctx, round_k, batch_id) -> {"verified": int, "lost": [task_id...]}` — drains the result manifest, applies verdicts to DB + per-problem state, marks unverified-after-timeout tasks lost.
  - `run_round_batch(ctx, max_rounds=5, round_timeout=1800.0, poll=5.0) -> {"solved": [...], "open": [...], "rounds": int}` — the full loop: per round, generate+commit, poll `results_ready` until ready or `round_timeout`, collect+apply; stop when no open problems or `max_rounds`.
  - `ctx` is a dataclass-like dict: `{"db": conn, "relay": relay, "problems": {problem_id: prob}, "ask_fn": fn, "retrieve_fn": fn, "system": str, "goal": "correct", "state_dir": path}` where `prob` has `name, reference_code, entry_point, prompt_text`.

- [ ] **Step 1: Write the failing tests** (end-to-end in-process: driver commits, the Task-4 drainer plays CN, driver collects)

```python
# distill/geak/tests/test_round_driver.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sandbox", "npu-kernelgym"))
from geak import round_driver as rd, track_db


class FakeRelay:
    def __init__(self):
        self.q = {}
    def enqueue(self, queue, item):
        self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        items = self.q.get(queue, []); return items.pop(0) if items else None
    def stats(self):
        return {k: len(v) for k, v in self.q.items()}


def _prob(pid):
    return {"problem_id": pid, "name": pid, "reference_code": "ref",
            "entry_point": "Model", "prompt_text": "make a kernel"}


def _ctx(tmp_path, ask_fn, problems):
    db = track_db.connect(str(tmp_path / "t.db"))
    return {"db": db, "relay": FakeRelay(),
            "problems": {p["problem_id"]: p for p in problems},
            "ask_fn": ask_fn, "retrieve_fn": lambda *a: [],
            "system": "sys", "goal": "correct", "state_dir": str(tmp_path / "state")}


def test_task_id_scheme():
    assert rd.task_id_for("p1", 3) == "p1#r3"
    assert rd.task_id_for("p1", 3, retry=1) == "p1#r3.1"


def test_one_round_marks_solved(tmp_path):
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    out = rd.generate_and_commit_round(ctx, 0)
    assert out["batch_id"] == "r0" and out["manifest"]["count"] == 1
    # CN verifies p1 as a strict pass
    import npu_batch_drainer as d
    d.drain_once(ctx["relay"], pending_dir=str(tmp_path / "p"),
                 verify_fn=lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                                      "correct": True, "ast_compliant": True, "speedup": 2.0},
                 inflight_path=str(tmp_path / "ig.json"))
    res = rd.collect_and_apply_round(ctx, 0, "r0")
    assert res["verified"] == 1 and res["lost"] == []
    assert [p["problem_id"] for p in track_db.open_problems(ctx["db"])] == []   # solved

def test_full_run_stops_when_all_solved(tmp_path):
    # round 0: p1 fails, p2 passes; round 1: p1 passes -> all solved in 2 rounds
    seen = {"p1": 0}
    def ask(m):
        return ("```python\nclass ModelNew: pass\n```", None)
    ctx = _ctx(tmp_path, ask_fn=ask, problems=[_prob("p1"), _prob("p2")])

    def verdict_for(tid):
        pid, _, rnd = tid.partition("#")
        if pid == "p2":
            return {"correct": True, "ast_compliant": True, "speedup": 1.2}
        return {"correct": rnd == "r1", "ast_compliant": True, "speedup": 1.0}

    import npu_batch_drainer as d
    # drive 2 rounds manually, simulating CN between commit and collect
    for k in range(2):
        out = rd.generate_and_commit_round(ctx, k)
        if out["batch_id"]:
            d.drain_once(ctx["relay"], pending_dir=str(tmp_path / f"p{k}"),
                         verify_fn=lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                                              **verdict_for(t["task_id"])},
                         inflight_path=str(tmp_path / f"ig{k}.json"))
            rd.collect_and_apply_round(ctx, k, out["batch_id"])
    assert [p["problem_id"] for p in track_db.open_problems(ctx["db"])] == []

def test_lost_task_marked_when_no_result(tmp_path):
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    rd.generate_and_commit_round(ctx, 0)
    # CN never runs -> no result manifest; collect with timeout=0 marks the task lost
    res = rd.collect_and_apply_round(ctx, 0, "r0", round_timeout=0.0)
    assert res["lost"] == ["p1#r0"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd distill && $PY -m pytest geak/tests/test_round_driver.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'geak.round_driver'`.

- [ ] **Step 3: Implement `round_driver.py`**

```python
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
    out = apply_candidate(state, cand, ev, ctx["goal"])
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd distill && $PY -m pytest geak/tests/test_round_driver.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add distill/geak/round_driver.py distill/geak/tests/test_round_driver.py
git commit -m "feat(geak): round-based BSP scheduler (generate-all -> commit -> drain -> advance)"
```

---

### Task 8: Bash launcher + docs

**Files:**
- Create: `distill/geak/run_round_batch.py` (thin CLI that builds `ctx` from a problems jsonl + env and calls `run_round_batch`)
- Create: `distill/geak/run_round_batch.sh` (detached, resumable launcher — the "本机用 bash 脚本" entry point)
- Modify: `docs/distributed-inference-verification.md` (add a "Round-based batch mode" subsection under §2)
- Test: `distill/geak/tests/test_run_round_batch_cli.py`

**Interfaces:**
- Consumes: `round_driver.run_round_batch`, `track_db.connect`, `relay_client.Relay`, `opus_client.ask_opus`, `geak.rag.retrieve`, the problems jsonl format (`{name, reference_code, entry_point, prompt_text, ...}`).
- Produces: `build_ctx(problems_path, db_path, relay, state_dir, system, goal) -> ctx`; `main(argv)` wiring `--problems --out-dir --limit --max-rounds --goal`.

- [ ] **Step 1: Write the failing test** (CLI builds a valid ctx from a jsonl; no network)

```python
# distill/geak/tests/test_run_round_batch_cli.py
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import run_round_batch as cli


class FakeRelay:
    def __init__(self): self.q = {}
    def enqueue(self, q, i): self.q.setdefault(q, []).append(i); return len(self.q[q])
    def dequeue(self, q, wait=0):
        v = self.q.get(q, []); return v.pop(0) if v else None
    def stats(self): return {k: len(v) for k, v in self.q.items()}


def test_build_ctx_loads_problems(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"), system="sys", goal="correct")
    assert "p1" in ctx["problems"]
    assert ctx["problems"]["p1"]["problem_id"] == "p1"
    assert callable(ctx["ask_fn"]) and callable(ctx["retrieve_fn"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd distill && $PY -m pytest geak/tests/test_run_round_batch_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'geak.run_round_batch'`.

- [ ] **Step 3: Implement `run_round_batch.py`**

```python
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
              goal="correct", ask_fn=_ask_fn, retrieve_fn=retrieve):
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
            "goal": goal, "state_dir": state_dir}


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
    ap.add_argument("--round-timeout", type=float, default=1800.0)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    ctx = build_ctx(args.problems, os.path.join(args.out_dir, "track.db"),
                    _make_relay(), os.path.join(args.out_dir, "state"), goal=args.goal)
    if args.limit:
        ctx["problems"] = dict(list(ctx["problems"].items())[:args.limit])
    summary = round_driver.run_round_batch(ctx, max_rounds=args.max_rounds,
                                           round_timeout=args.round_timeout)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd distill && $PY -m pytest geak/tests/test_run_round_batch_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Create `run_round_batch.sh`** (detached, resumable — mirrors the `run_set.py` launch pattern in CLAUDE.md)

```bash
#!/usr/bin/env bash
# GB10 launcher for the round-based batch pipeline. Detached + resumable
# (SQLite track.db + per-problem state files persist; re-running continues).
#
#   RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<tok> \
#     bash distill/geak/run_round_batch.sh problems/problems_npu.jsonl results/npu_batch_r1 8
set -euo pipefail
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
EXP=/home/yubaifeng/e84381970/drkernel-lab/distill
PROBLEMS="${1:?usage: run_round_batch.sh PROBLEMS OUT_DIR [LIMIT] [MAX_ROUNDS]}"
OUT_DIR="${2:?missing OUT_DIR}"
LIMIT="${3:-0}"
MAX_ROUNDS="${4:-5}"

: "${RELAY_URL:?set RELAY_URL=https://47.76.103.20}"
: "${RELAY_TOKEN:?set RELAY_TOKEN=<relay token>}"

mkdir -p "$EXP/$OUT_DIR" "$EXP/logs"
LOG="$EXP/logs/$(basename "$OUT_DIR").log"
echo "[run-round-batch] problems=$PROBLEMS out=$OUT_DIR limit=$LIMIT max_rounds=$MAX_ROUNDS log=$LOG"
setsid nohup "$PY" "$EXP/geak/run_round_batch.py" \
  --problems "$EXP/$PROBLEMS" --out-dir "$EXP/$OUT_DIR" \
  --limit "$LIMIT" --max-rounds "$MAX_ROUNDS" >> "$LOG" 2>&1 &
disown
echo "[run-round-batch] launched pid=$! ; tail -f $LOG"
```

- [ ] **Step 6: Append the doc subsection** to `docs/distributed-inference-verification.md` (under §2):

```markdown
### Round-based batch mode (recommended when the CN link is flaky)

Instead of a long-lived CN daemon, GB10 generates a whole **round** of kernels
locally (one per still-open problem), commits them as ONE batch
(`code_queue` items + a `code_ctrl` manifest written last), and polls for the
result manifest. CN runs `npu_batch_drainer.py` from cron: one `GET /stats`, and
if `code_ctrl>0` it drains the whole batch, verifies all, pushes results +
`result_ctrl` (last), and exits. The CN connection only lives for one drain
(minutes), not the whole job. Alignment is tracked in a GB10 SQLite DB
(`track.db`); see `docs/superpowers/specs/2026-06-22-relay-batch-bsp-pipeline-design.md`.

GB10:  `RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<tok> bash distill/geak/run_round_batch.sh problems/<set>.jsonl results/<name> <limit>`
CN:    crontab `*/3 * * * * .../cluster/queue-relay/run_npu_drainer.sh >> ~/eason/drainer.log 2>&1`
```

- [ ] **Step 7: Commit**

```bash
git add distill/geak/run_round_batch.py distill/geak/run_round_batch.sh distill/geak/tests/test_run_round_batch_cli.py docs/distributed-inference-verification.md
chmod +x distill/geak/run_round_batch.sh
git commit -m "feat(geak): round-batch CLI + bash launcher + cross-site docs"
```

---

## Final integration check (after all tasks)

- [ ] **Run the full new + adjacent test suites**

```bash
cd cluster/queue-relay && $PY -m pytest tests/ -v
cd sandbox/npu-kernelgym && $PY -m pytest npu_verify/tests/ -v
cd distill && $PY -m pytest geak/tests/test_track_db.py geak/tests/test_relay_batch.py \
  geak/tests/test_geak_loop_steps.py geak/tests/test_round_driver.py \
  geak/tests/test_run_round_batch_cli.py -v
```
Expected: all PASS.

- [ ] **Redeploy the relay** so the control queues exist on the VPS:

```bash
bash cluster/queue-relay/deploy.sh   # then curl -ks https://127.0.0.1/health on the VPS
```

- [ ] **Smoke test the protocol against the live relay** (GB10 side, tiny 1-problem batch) before a real run, and confirm a CN `bash run_npu_drainer.sh` round-trips a verdict.

---

## Self-review notes (spec coverage)

- Spec §3 architecture → Tasks 3 (commit/drain), 4 (drainer), 7 (round-driver). ✓
- Spec §4 manifest protocol (manifest-last, /stats readiness, id validation) → Tasks 3 + 4. ✓
- Spec §5 tracking DB + idempotency + suspend/resume → Tasks 2 (DB), 6 (state functions), 7 (state files). ✓
- Spec §6 invariants + failure matrix: single-batch reset (Task 3 `reset_relay_batch`), inflight crash recovery (Task 4), lost-task detection (Task 7 `collect_and_apply_round`). Lost-task *resubmit* is implemented as `mark_lost`; automatic recovery-mini-batch resubmission is deferred to a follow-up (the safety net currently surfaces lost ids in the summary for a manual/next-run re-issue). ✓ (with noted deferral)
- Spec §7 components table → all files created/modified as listed. ✓
- Spec §9 two-phase split → Phase 1 (Tasks 1–5) is independently testable; Phase 2 (Tasks 6–8) builds on it. ✓
- Spec §10 docs → Tasks 5 (runbook) + 8 (verification doc). ✓

**Deferred (not in this plan, flagged for a follow-up):** automatic resubmission of `lost` tasks as a recovery mini-batch with `.{retry}` task_ids (Task 7 currently marks them lost and reports them; re-issuing is manual or a next-round regeneration). GB10 crash-mid-commit auto-recovery uses `reset_relay_batch` but is not yet wired into `run_round_batch` startup.
