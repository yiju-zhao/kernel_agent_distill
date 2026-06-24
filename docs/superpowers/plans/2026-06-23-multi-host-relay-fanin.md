# Multi-host relay fan-in — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let N GB10 generators share one relay + one CN drainer concurrently by namespacing every queue with a `host_id`, so each verdict routes back to its originating host and `(host_id, task_id)` is the ordered mapping key.

**Architecture:** Queue name = `{base}:{host_id}` (`base ∈ {code_queue, code_ctrl, result_queue, result_ctrl}`). The relay accepts these by pattern and `/stats` reports live queues; each generator threads its `host_id` through the batch client + round driver; the CN drainer discovers active hosts from `/stats` and drains/routes each host's batch independently. `host_id=""` reproduces today's single-host bare-name behavior.

**Tech Stack:** Python 3.10 (stdlib only on the relay/CN path), SQLite, pytest. Builds on the round-based batch (BSP) pipeline already on this branch.

## Global Constraints

- Python interpreter for all runs/tests: `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10` (call it `$PY`).
- Relay + CN code stays **stdlib-only**.
- Queue grammar: `{base}` or `{base}:{host_id}`; `base ∈ {code_queue, code_ctrl, result_queue, result_ctrl}`; `host_id` matches `^[A-Za-z0-9_-]{1,64}$` (no `:`, no spaces). `host_id == ""` ⇒ bare base name (legacy single-host) and MUST stay behavior-identical to today.
- The relay accepts only those four logical queues (bare or `:host`-suffixed) — same security property as the fixed whitelist it replaces.
- `(host_id, task_id)` is the mapping key. A host touches only `*:{its host_id}` queues; cross-host access is never allowed.
- Single-batch-in-flight is now **per host**. Fairness is automatic (≤1 batch waiting per host).
- The batch pipeline's orphan-safe collect semantics are preserved per host (apply only this batch's `task_id`s; discard orphans).
- Back-compat: every existing test and the single-host deployment must keep passing unchanged.

---

### Task 1: Relay — pattern-validated queues + live `/stats`

**Files:**
- Modify: `cluster/queue-relay/shim.py` (add `import re`; add `is_allowed_queue` + `live_queue_stats`; swap the `do_POST` membership check at line 188 and the `do_GET /stats` body at line 177)
- Test: `cluster/queue-relay/tests/test_shim_namespaced_queues.py`

**Interfaces:**
- Consumes: existing `shim.enqueue`, `shim.dequeue`, `shim.qlen`, `shim._db`, `shim.ALLOWED_QUEUES`.
- Produces: `is_allowed_queue(name) -> bool`; `live_queue_stats() -> dict[str,int]`; `/enqueue`+`/dequeue` accept `{base}:{host}`; `/stats` reports every queue currently holding items plus the four bare bases at 0.

- [ ] **Step 1: Write the failing tests**

```python
# cluster/queue-relay/tests/test_shim_namespaced_queues.py
from test_shim_server import load_shim   # prepend-import: tests/ is on sys.path, no `tests.` package

def test_is_allowed_queue_accepts_bare_and_namespaced():
    shim = load_shim()
    assert shim.is_allowed_queue("code_queue")
    assert shim.is_allowed_queue("result_ctrl")
    assert shim.is_allowed_queue("code_ctrl:gb10a")
    assert shim.is_allowed_queue("result_queue:GB10-b_1")

def test_is_allowed_queue_rejects_bad():
    shim = load_shim()
    assert not shim.is_allowed_queue("evil")
    assert not shim.is_allowed_queue("code_queue:bad:name")     # two colons
    assert not shim.is_allowed_queue("code_queue:")             # empty host
    assert not shim.is_allowed_queue("code_queue:" + "x" * 65)  # host too long
    assert not shim.is_allowed_queue("other_queue:gb10a")       # not a known base
    assert not shim.is_allowed_queue("code_queue:bad host")     # space

def test_namespaced_enqueue_dequeue_and_live_stats(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    shim._db().close()
    shim.enqueue("code_queue:gb10a", {"task_id": "p1#r0"})
    s = shim.live_queue_stats()
    assert s["code_queue:gb10a"] == 1
    assert s["code_queue"] == 0                         # bare base always present at 0
    assert shim.dequeue("code_queue:gb10a") == {"task_id": "p1#r0"}
    assert "code_queue:gb10a" not in shim.live_queue_stats()   # drained-empty queue drops out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd cluster/queue-relay && $PY -m pytest tests/test_shim_namespaced_queues.py -v`
Expected: FAIL with `AttributeError: module ... has no attribute 'is_allowed_queue'`.

- [ ] **Step 3: Implement in `shim.py`**

Add `re` to the imports line (line 18, `import http.server, ssl, json, sqlite3, threading, time, os, hmac` → append `, re`). After the `ALLOWED_QUEUES = {...}` line (23), add:

```python
_QUEUE_RE = re.compile(r"^(code_queue|code_ctrl|result_queue|result_ctrl):[A-Za-z0-9_-]{1,64}$")


def is_allowed_queue(name):
    """Accept the four bare base queues or a `{base}:{host_id}` namespaced form."""
    return name in ALLOWED_QUEUES or bool(_QUEUE_RE.match(name))


def live_queue_stats():
    """Report every queue currently holding items, plus the four bare bases at 0
    (so the drainer can discover active hosts from code_ctrl:* keys)."""
    c = _db()
    rows = c.execute("SELECT qname, COUNT(*) FROM q GROUP BY qname").fetchall()
    c.close()
    stats = {qn: 0 for qn in ALLOWED_QUEUES}
    for qname, n in rows:
        stats[qname] = n
    return stats
```

Replace the `/stats` handler body (line 177) `return self._send(200, {q: qlen(q) for q in sorted(ALLOWED_QUEUES)})` with:
```python
            return self._send(200, live_queue_stats())
```

Replace the `do_POST` guard (line 188) `if q not in ALLOWED_QUEUES:` with:
```python
        if not is_allowed_queue(q):
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd cluster/queue-relay && $PY -m pytest tests/test_shim_namespaced_queues.py tests/test_shim_server.py tests/test_shim_control_queues.py -v`
Expected: PASS (new file + existing shim tests, no regression).

- [ ] **Step 5: Commit**

```bash
git add cluster/queue-relay/shim.py cluster/queue-relay/tests/test_shim_namespaced_queues.py
git commit -m "feat(relay): accept {base}:{host_id} queues by pattern + live-queue /stats"
```

> **Deploy note (not a code step):** the VPS relay must be redeployed (`bash cluster/queue-relay/deploy.sh`) before multi-host runs.

---

### Task 2: `relay_batch.py` — host_id namespacing

**Files:**
- Modify: `distill/geak/relay_batch.py` (add `import re`, `_HOST_ID_RE`, `validate_host_id`, `q`; add `host_id=""` to `commit_batch`, `results_ready`, `drain_results`, `reset_relay_batch`)
- Test: `distill/geak/tests/test_relay_batch_namespacing.py`

**Interfaces:**
- Produces: `q(base, host_id) -> str`; `validate_host_id(host_id) -> str` (raises `ValueError` on bad, returns `host_id` on ok, `""` allowed); `commit_batch(relay, db, batch_id, round_k, tasks, host_id="")`; `results_ready(relay, host_id="")`; `drain_results(relay, wait=25, host_id="")`; `reset_relay_batch(relay, host_id="")`.

- [ ] **Step 1: Write the failing tests**

```python
# distill/geak/tests/test_relay_batch_namespacing.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from geak import relay_batch, track_db


class FakeRelay:
    def __init__(self): self.q = {}
    def enqueue(self, queue, item): self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        v = self.q.get(queue, []); return v.pop(0) if v else None
    def stats(self): return {k: len(v) for k, v in self.q.items()}


def test_q_helper():
    assert relay_batch.q("code_queue", "") == "code_queue"
    assert relay_batch.q("code_queue", "gb10a") == "code_queue:gb10a"


def test_validate_host_id():
    assert relay_batch.validate_host_id("") == ""
    assert relay_batch.validate_host_id("gb10a") == "gb10a"
    for bad in ("a:b", "x" * 65, "bad host", "a/b"):
        with pytest.raises(ValueError):
            relay_batch.validate_host_id(bad)


def test_commit_batch_namespaced_targets_only_host_queues(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1", "kernel_code": "a"}]
    track_db.create_batch(c, "r0", 0, tasks)
    relay_batch.commit_batch(r, c, "r0", 0, tasks, host_id="gb10a")
    assert r.q["code_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert "code_ctrl:gb10a" in r.q
    assert "code_queue" not in r.q and "code_ctrl" not in r.q   # bare untouched


def test_results_ready_and_drain_namespaced():
    r = FakeRelay()
    r.enqueue("result_queue:gb10a", {"task_id": "p1#r0"})
    r.enqueue("result_ctrl:gb10a", {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]})
    assert relay_batch.results_ready(r, host_id="gb10a") is True
    assert relay_batch.results_ready(r, host_id="gb10b") is False   # isolated
    out = relay_batch.drain_results(r, host_id="gb10a")
    assert [x["task_id"] for x in out["results"]] == ["p1#r0"]


def test_bare_fallback_unchanged(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1"}]
    track_db.create_batch(c, "r0", 0, tasks)
    relay_batch.commit_batch(r, c, "r0", 0, tasks)        # no host_id
    assert "code_queue" in r.q and "code_ctrl" in r.q     # bare names
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd distill && $PY -m pytest geak/tests/test_relay_batch_namespacing.py -v`
Expected: FAIL with `AttributeError: module 'geak.relay_batch' has no attribute 'q'`.

- [ ] **Step 3: Implement in `relay_batch.py`**

Add after the `from geak import track_db` import:
```python
import re

_HOST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_host_id(host_id):
    """Empty host_id (legacy single-host) is allowed; otherwise enforce the charset."""
    if host_id and not _HOST_ID_RE.match(host_id):
        raise ValueError(f"invalid host_id {host_id!r}: must match [A-Za-z0-9_-]{{1,64}}")
    return host_id


def q(base, host_id):
    return base if not host_id else f"{base}:{host_id}"
```

Rewrite the four functions to thread `host_id` (keep the manifest-LAST / drain logic identical):
```python
def commit_batch(relay, db, batch_id, round_k, tasks, host_id=""):
    validate_host_id(host_id)
    for t in tasks:
        relay.enqueue(q(CODE_QUEUE, host_id), t)
        track_db.mark_enqueued(db, t["task_id"])
    manifest = {"batch_id": batch_id, "round": round_k, "count": len(tasks),
                "task_ids": [t["task_id"] for t in tasks], "kind": "code"}
    relay.enqueue(q(CODE_CTRL, host_id), manifest)   # LAST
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


def reset_relay_batch(relay, host_id=""):
    """Drain this host's code side to empty — the per-host reset primitive."""
    drained = 0
    for base in (CODE_CTRL, CODE_QUEUE):
        while relay.dequeue(q(base, host_id)) is not None:
            drained += 1
    return drained
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd distill && $PY -m pytest geak/tests/test_relay_batch_namespacing.py geak/tests/test_relay_batch.py -v`
Expected: PASS (new + existing `test_relay_batch.py`, since bare calls default `host_id=""`).

- [ ] **Step 5: Commit**

```bash
git add distill/geak/relay_batch.py distill/geak/tests/test_relay_batch_namespacing.py
git commit -m "feat(geak): host_id namespacing in relay_batch (bare fallback preserved)"
```

---

### Task 3: `round_driver.py` — thread `ctx["host_id"]`

**Files:**
- Modify: `distill/geak/round_driver.py` (`generate_and_commit_round` commit call; `collect_and_apply_round` result-queue names)
- Test: `distill/geak/tests/test_round_driver.py` (add one namespaced-isolation test)

**Interfaces:**
- Consumes: `relay_batch.commit_batch(..., host_id=...)`, `relay_batch.q`.
- Produces: round driver reads/writes `*:{ctx["host_id"]}` queues; `ctx` may carry `"host_id"` (absent ⇒ `""`).

- [ ] **Step 1: Write the failing test** (append to `distill/geak/tests/test_round_driver.py`)

```python
def test_round_driver_uses_host_namespaced_queues(tmp_path):
    ctx = _ctx(tmp_path, ask_fn=lambda m: ("```python\nclass ModelNew: pass\n```", None),
               problems=[_prob("p1")])
    ctx["host_id"] = "gb10a"
    out = rd.generate_and_commit_round(ctx, 0)
    assert out["batch_id"] == "r0"
    relay = ctx["relay"]
    assert "code_queue:gb10a" in relay.q and "code_ctrl:gb10a" in relay.q
    assert "code_queue" not in relay.q          # nothing on the bare channel
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd distill && $PY -m pytest geak/tests/test_round_driver.py::test_round_driver_uses_host_namespaced_queues -v`
Expected: FAIL (tasks land on bare `code_queue`, not `code_queue:gb10a`).

- [ ] **Step 3: Implement in `round_driver.py`**

In `generate_and_commit_round`, change the commit call:
```python
    manifest = relay_batch.commit_batch(ctx["relay"], db, batch_id, round_k, batch,
                                        host_id=ctx.get("host_id", ""))
```

In `collect_and_apply_round`, namespace the three result-queue literals. After `relay = ctx["relay"]`, add:
```python
    host_id = ctx.get("host_id", "")
    rc, rq = relay_batch.q("result_ctrl", host_id), relay_batch.q("result_queue", host_id)
```
Then replace `relay.stats().get("result_ctrl", 0)` with `relay.stats().get(rc, 0)`, `relay.dequeue("result_ctrl")` with `relay.dequeue(rc)`, and `relay.dequeue("result_queue")` with `relay.dequeue(rq)`. (The `expected` set, idempotent apply, and orphan-discard logic are unchanged.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd distill && $PY -m pytest geak/tests/test_round_driver.py -v`
Expected: PASS (new test + all existing round_driver tests; the existing ones omit `host_id` ⇒ `""` ⇒ bare names unchanged).

- [ ] **Step 5: Commit**

```bash
git add distill/geak/round_driver.py distill/geak/tests/test_round_driver.py
git commit -m "feat(geak): thread host_id through round_driver commit + collect"
```

---

### Task 4: CLI/launcher — `--host-id` / `RELAY_HOST_ID`

**Files:**
- Modify: `distill/geak/run_round_batch.py` (`build_ctx` gains `host_id`; `main` adds `--host-id`); `distill/geak/run_round_batch.sh` (echo HOST_ID for visibility)
- Test: `distill/geak/tests/test_run_round_batch_cli.py` (add a host_id assertion)

**Interfaces:**
- Consumes: `relay_batch.validate_host_id`.
- Produces: `build_ctx(..., host_id="")` puts `"host_id"` in the returned ctx; `--host-id` defaults to env `RELAY_HOST_ID`, else `""`.

- [ ] **Step 1: Write the failing test** (append to `distill/geak/tests/test_run_round_batch_cli.py`)

```python
def test_build_ctx_sets_host_id(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"), system="sys", goal="correct",
                        host_id="gb10a")
    assert ctx["host_id"] == "gb10a"

def test_build_ctx_defaults_host_id_empty(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"))
    assert ctx["host_id"] == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd distill && $PY -m pytest geak/tests/test_run_round_batch_cli.py -v`
Expected: FAIL (`build_ctx` has no `host_id` param / ctx lacks `host_id`).

- [ ] **Step 3: Implement in `run_round_batch.py`**

Add `host_id=""` to the `build_ctx` signature (line 34) and `"host_id": host_id` to its returned dict. In `main`, add the argument and validate + thread it:
```python
    ap.add_argument("--host-id", default=os.environ.get("RELAY_HOST_ID", ""),
                    help="unique id for this generator; namespaces its relay queues "
                         "(empty = single-host legacy bare names)")
```
Import and validate at the top of `main` after parsing:
```python
    from geak.relay_batch import validate_host_id
    validate_host_id(args.host_id)
```
Pass it into the `build_ctx(...)` call (the call near line 70): add `host_id=args.host_id`.

In `run_round_batch.sh`, after the existing `echo "[run-round-batch] ..."` line, add:
```bash
echo "[run-round-batch] host_id=${RELAY_HOST_ID:-<single-host>}"
```
(The CLI reads `RELAY_HOST_ID` from the inherited env by default — no other launcher change needed.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd distill && $PY -m pytest geak/tests/test_run_round_batch_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add distill/geak/run_round_batch.py distill/geak/run_round_batch.sh distill/geak/tests/test_run_round_batch_cli.py
git commit -m "feat(geak): --host-id / RELAY_HOST_ID for the round-batch CLI + launcher"
```

---

### Task 5: CN drainer — multi-host loop + per-host routing + headline test

**Files:**
- Modify: `sandbox/npu-kernelgym/npu_batch_drainer.py` (add `import re`, `_iter_pending_paths` import, `_q`, `_inflight_path`, `_inflight_hosts`, `_flush_pending`, `discover_pending_hosts`, `drain_host_once`; refactor `drain_once` into a thin wrapper; add `drain_all`; `main` calls `drain_all`)
- Test: `sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py`

**Interfaces:**
- Consumes: existing `eval_on_sandbox`, `compact_result_item`, `save_pending_result`, `default_pending_dir`, `make_relay_from_env`, `_iter_pending_paths` (from `npu_verify_worker`); `map_evaluation_result`.
- Produces: `_q(base, host_id)`; `discover_pending_hosts(relay) -> list[str]`; `drain_host_once(relay, host_id="", pending_dir=None, verify_fn=verify_task, inflight_path=None) -> dict`; `drain_all(relay, pending_dir=None, verify_fn=verify_task) -> dict`; `drain_once(...)` stays as the single-host wrapper (existing tests rely on it).

- [ ] **Step 1: Write the failing tests**

```python
# sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # sandbox/npu-kernelgym
REPO = os.path.dirname(os.path.dirname(ROOT))          # repo root
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(REPO, "distill"))      # for the headline test's round_driver import
import npu_batch_drainer as d


class FakeRelay:
    def __init__(self): self.q = {}
    def enqueue(self, queue, item): self.q.setdefault(queue, []).append(item); return len(self.q[queue])
    def dequeue(self, queue, wait=0):
        v = self.q.get(queue, []); return v.pop(0) if v else None
    def stats(self): return {k: len(v) for k, v in self.q.items()}


def _seed_host(r, host):
    r.enqueue(f"code_queue:{host}", {"task_id": f"p1#r0", "batch_id": "r0"})
    r.enqueue(f"code_ctrl:{host}", {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]})


def _fake_verify(task):
    return {"task_id": task["task_id"], "batch_id": task.get("batch_id"),
            "correct": True, "ast_compliant": True}


def test_discover_pending_hosts():
    r = FakeRelay(); _seed_host(r, "gb10a"); _seed_host(r, "gb10b")
    r.enqueue("code_ctrl", {"x": 1})           # a legacy bare batch too
    assert d.discover_pending_hosts(r) == ["", "gb10a", "gb10b"]


def test_drain_all_routes_each_host_to_its_own_result_channel(tmp_path):
    r = FakeRelay(); _seed_host(r, "gb10a"); _seed_host(r, "gb10b")
    out = d.drain_all(r, pending_dir=str(tmp_path / "p"), verify_fn=_fake_verify)
    assert r.q["result_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert r.q["result_queue:gb10b"][0]["task_id"] == "p1#r0"
    assert "result_ctrl:gb10a" in r.q and "result_ctrl:gb10b" in r.q
    assert "result_queue" not in r.q           # no cross-channel leakage
    assert out["gb10a"]["status"] == "drained" and out["gb10b"]["status"] == "drained"


def test_drain_host_once_resumes_per_host_inflight(tmp_path):
    import json
    inflight = str(tmp_path / ".npu_drainer_inflight.gb10a.json")
    with open(inflight, "w") as fh:
        json.dump({"manifest": {"batch_id": "r0", "count": 1, "task_ids": ["p1#r0"]},
                   "tasks": [{"task_id": "p1#r0", "batch_id": "r0"}]}, fh)
    r = FakeRelay()    # nothing on the relay — must come from inflight
    out = d.drain_host_once(r, "gb10a", pending_dir=str(tmp_path / "p"),
                            verify_fn=_fake_verify, inflight_path=inflight)
    assert out["status"] == "drained" and out["host"] == "gb10a"
    assert r.q["result_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert not os.path.exists(inflight)


def test_headline_two_hosts_no_cross_pickup(tmp_path):
    """Hosts A and B commit over one relay; drain_all serves both; each host's
    collect applies ONLY its own verdict. Distinct problems per host (pa vs pb)
    give distinct task_ids, so a broken shared-channel impl would mis-route and
    fail (A would see pb#r0, not in its expected set -> pa#r0 lost)."""
    from geak import round_driver as rd, track_db

    relay = FakeRelay()

    def _ctx(host, prob_id):
        db = track_db.connect(str(tmp_path / f"{host}.db"))
        return {"db": db, "relay": relay, "problems": {prob_id: {
                    "problem_id": prob_id, "name": prob_id, "reference_code": "ref",
                    "entry_point": "Model", "prompt_text": "go"}},
                "ask_fn": lambda m: ("```python\nclass ModelNew: pass\n```", None),
                "retrieve_fn": lambda *a: [], "system": "s", "goal": "correct",
                "state_dir": str(tmp_path / f"state_{host}"), "host_id": host}

    ca = _ctx("gb10a", "pa")
    cb = _ctx("gb10b", "pb")
    rd.generate_and_commit_round(ca, 0)
    rd.generate_and_commit_round(cb, 0)
    # one CN pass verifies both hosts' batches
    d.drain_all(relay, pending_dir=str(tmp_path / "p"),
                verify_fn=lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                                     "correct": True, "ast_compliant": True, "speedup": 1.0})
    ra = rd.collect_and_apply_round(ca, 0, "r0")
    rb = rd.collect_and_apply_round(cb, 0, "r0")
    assert ra["verified"] == 1 and ra["lost"] == []
    assert rb["verified"] == 1 and rb["lost"] == []
    assert track_db.open_problems(ca["db"]) == []   # A solved its own problem (pa)
    assert track_db.open_problems(cb["db"]) == []   # B solved its own problem (pb)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd sandbox/npu-kernelgym && $PY -m pytest npu_verify/tests/test_batch_drainer_multihost.py -v`
Expected: FAIL with `AttributeError: module 'npu_batch_drainer' has no attribute 'discover_pending_hosts'`.

- [ ] **Step 3: Implement in `npu_batch_drainer.py`**

Add `import re` (top). Extend the `npu_verify_worker` import to also bring `_iter_pending_paths`:
```python
from npu_verify_worker import (eval_on_sandbox, compact_result_item,
                               save_pending_result, flush_pending_results,
                               default_pending_dir, make_relay_from_env,
                               _iter_pending_paths)
```
Add helpers (after `INFLIGHT = ...`):
```python
def _q(base, host_id):
    return base if not host_id else f"{base}:{host_id}"


def _inflight_path(host_id):
    return os.path.join(HERE, f".npu_drainer_inflight.{host_id or 'default'}.json")


_INFLIGHT_RE = re.compile(r"^\.npu_drainer_inflight\.(.+)\.json$")


def _inflight_hosts():
    hosts = []
    try:
        names = os.listdir(HERE)
    except OSError:
        return hosts
    for name in names:
        m = _INFLIGHT_RE.match(name)
        if m:
            tag = m.group(1)
            hosts.append("" if tag == "default" else tag)
    return hosts


def _flush_pending(relay, pending_dir):
    """Push leftover verdicts from a prior crash, each to ITS host's result_queue."""
    for path in _iter_pending_paths(pending_dir):
        with open(path) as fh:
            item = json.load(fh)
        relay.enqueue(_q("result_queue", item.get("host_id", "")), item)
        os.unlink(path)


def discover_pending_hosts(relay):
    """Hosts that currently have a complete batch waiting (code_ctrl[:host] > 0)."""
    hosts = set()
    for qname, n in relay.stats().items():
        if n <= 0:
            continue
        if qname == "code_ctrl":
            hosts.add("")
        elif qname.startswith("code_ctrl:"):
            hosts.add(qname.split(":", 1)[1])
    return sorted(hosts)
```
Add the parameterized core and refactor `drain_once` into a wrapper; replace the existing `drain_once` (lines 72-101) with:
```python
def drain_host_once(relay, host_id="", pending_dir=None, verify_fn=verify_task, inflight_path=None):
    pending_dir = pending_dir or default_pending_dir()
    inflight_path = inflight_path or _inflight_path(host_id)
    cq, cc = _q("code_queue", host_id), _q("code_ctrl", host_id)
    rq, rc = _q("result_queue", host_id), _q("result_ctrl", host_id)

    state = _load_inflight(inflight_path)
    if state is None:
        if relay.stats().get(cc, 0) == 0:
            return {"status": "idle", "host": host_id}
        manifest = relay.dequeue(cc)
        tasks = [t for t in (relay.dequeue(cq)
                             for _ in range(int(manifest["count"]))) if t is not None]
        _save_inflight(inflight_path, manifest, tasks)   # BEFORE verify (destructive dequeue)
    else:
        manifest, tasks = state["manifest"], state["tasks"]

    drained_ids = [t["task_id"] for t in tasks]
    discrepancy = _id_discrepancy(drained_ids, manifest.get("task_ids", []))
    for t in tasks:
        item = verify_fn(t)
        item["host_id"] = host_id                        # for host-routed flush
        path = save_pending_result(pending_dir, item)
        relay.enqueue(rq, item)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    relay.enqueue(rc, {"batch_id": manifest.get("batch_id"), "count": len(tasks),
                       "task_ids": drained_ids, "kind": "result",
                       "discrepancy": discrepancy, "host_id": host_id})   # LAST
    _clear_inflight(inflight_path)
    return {"status": "drained", "host": host_id, "count": len(tasks), "discrepancy": discrepancy}


def drain_once(relay, pending_dir=None, verify_fn=verify_task, inflight_path=INFLIGHT):
    """Single-host (legacy) entry: flush then drain the bare-name channel."""
    pending_dir = pending_dir or default_pending_dir()
    _flush_pending(relay, pending_dir)
    out = drain_host_once(relay, "", pending_dir=pending_dir, verify_fn=verify_fn,
                          inflight_path=inflight_path)
    out.pop("host", None)
    return out


def drain_all(relay, pending_dir=None, verify_fn=verify_task):
    """Cron entry: flush leftovers, resume any per-host inflight, then drain every
    host that has a pending batch. Returns a per-host summary."""
    pending_dir = pending_dir or default_pending_dir()
    _flush_pending(relay, pending_dir)
    hosts = set(_inflight_hosts()) | set(discover_pending_hosts(relay))
    out = {}
    for host in sorted(hosts):
        out[host or "default"] = drain_host_once(relay, host, pending_dir=pending_dir,
                                                 verify_fn=verify_fn)
    return out or {"status": "idle"}
```
Change `main` to call `drain_all`:
```python
def main():
    relay = make_relay_from_env()
    out = drain_all(relay)
    print(f"[npu-drainer] {out}", flush=True)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd sandbox/npu-kernelgym && $PY -m pytest npu_verify/tests/test_batch_drainer_multihost.py npu_verify/tests/test_batch_drainer.py -v`
Expected: PASS — new multi-host tests **and** the existing `test_batch_drainer.py` (which calls `drain_once`, now a wrapper returning the same dict shape; the added `host_id` key on result items doesn't break its assertions).

- [ ] **Step 5: Commit**

```bash
git add sandbox/npu-kernelgym/npu_batch_drainer.py sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py
git commit -m "feat(npu): multi-host drainer (discover hosts, per-host drain + routing + inflight)"
```

---

### Task 6: Docs — multi-generator usage

**Files:**
- Modify: `docs/round-batch-pipeline-usage.md` (add a "Running multiple generators" section)
- Modify: `docs/distributed-inference-verification.md` (note per-host queue namespacing)
- Test: none (docs only)

**Interfaces:** none.

- [ ] **Step 1: Append to `docs/round-batch-pipeline-usage.md`** (new section before "## 9. Quick reference")

```markdown
## 8a. Running multiple generators (multi-host fan-in)

Several GB10s can share one relay + one CN drainer at once. Give each generator a
unique `RELAY_HOST_ID`; that namespaces its relay queues (`code_queue:{id}`, …), so
results route back only to it. `(host_id, task_id)` is the mapping key.

```bash
# GB10 "a"
RELAY_HOST_ID=gb10a OPUS_URL=http://127.0.0.1:8001 \
RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<token> \
  bash geak/run_round_batch.sh problems/problems_npu_conv.jsonl results/run_a 2 5
# GB10 "b" (a different machine)
RELAY_HOST_ID=gb10b ... bash geak/run_round_batch.sh problems/problems_npu_conv.jsonl results/run_b 2 5
```

The CN drainer needs **no change** — `npu_batch_drainer.py` discovers active hosts from
`/stats` each pass and drains every host's batch in turn (the NPU verifies serially; each
host has at most one batch in flight, so no host is starved). `host_id` must match
`[A-Za-z0-9_-]{1,64}` and be unique per machine. Omitting `RELAY_HOST_ID` uses the legacy
single-host bare queues — so a lone generator behaves exactly as before. The relay must be
redeployed once (`bash cluster/queue-relay/deploy.sh`) to accept the namespaced queues.
```

- [ ] **Step 2: Append a note to `docs/distributed-inference-verification.md`** (under the Round-based batch mode subsection)

```markdown
**Multi-generator:** queues are namespaced per generator as `{base}:{host_id}` when
`RELAY_HOST_ID` is set; the relay accepts them by pattern and `/stats` reports live queues,
so the CN drainer discovers and serves all active hosts. See
`docs/superpowers/specs/2026-06-23-multi-host-relay-fanin-design.md`.
```

- [ ] **Step 3: Commit**

```bash
git add docs/round-batch-pipeline-usage.md docs/distributed-inference-verification.md
git commit -m "docs: multi-generator (RELAY_HOST_ID) usage for the batch pipeline"
```

---

## Final integration check (after all tasks)

- [ ] **Run all touched suites**

```bash
cd cluster/queue-relay && $PY -m pytest tests/ -v
cd sandbox/npu-kernelgym && $PY -m pytest npu_verify/tests/ -v
cd distill && $PY -m pytest geak/tests/ -v
```
Expected: all PASS (new multi-host tests + every existing batch-pipeline test — single-host behavior unchanged).

- [ ] **Redeploy the relay** so namespaced queues are accepted on the VPS: `bash cluster/queue-relay/deploy.sh`.

---

## Self-review notes (spec coverage)

- Spec §4 (relay validator + live /stats) → Task 1. ✓
- Spec §5 (relay_batch host_id, round_driver threading, CLI/launcher) → Tasks 2, 3, 4. ✓
- Spec §6 (discover_pending_hosts, drain_host_once, drain_all, per-host inflight, host-routed flush) → Task 5. ✓
- Spec §7 invariants (cross-host isolation, per-host single-batch, orphan-safe per host, per-host reset) → enforced by namespacing in Tasks 2/3/5; reset in Task 2. ✓
- Spec §9 tests (validator accept/reject, namespaced round-trip + bare fallback, discovery, two-host routing, per-host inflight resume, headline no-cross-pickup) → Tasks 1, 2, 5. ✓
- Spec §11 docs → Task 6. ✓
- Back-compat: every task keeps `host_id=""`/bare paths and re-runs existing tests. ✓
```
