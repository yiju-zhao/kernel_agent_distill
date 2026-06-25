# Multi-server relay routing (`server_id` addressing) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `server_id` routing dimension so multiple CN verifier servers can share one relay — a host addresses each batch to a specific verifier (`code_queue:{server}:{host}`), verdicts return home by `host_id`, and no server picks up another's work.

**Architecture:** Generalize the existing `host_id` namespacing by one level on the **code side only**: `code_queue:{server_id}:{host_id}` / `code_ctrl:{server_id}:{host_id}`. The **result side stays host-keyed** (`result_queue:{host_id}`). Each CN drainer scopes its `/stats` discovery to `code_ctrl:{its server_id}:*`. `server_id == ""` is the legacy special case = today's exact single-server behavior, so existing deployments and tests are untouched.

**Tech Stack:** Python 3.10 (stdlib only on the relay + relay client), `pytest`, SQLite, the existing `Relay`/`FakeRelay` HTTPS queue abstraction.

## Global Constraints

- **Interpreter:** `PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10`. Run every test as `$PY -m pytest <path> -v`.
- **Repo root:** `/home/yubaifeng/e84381970/drkernel-lab` (all paths below are relative to it; `cd` there first).
- **id charset:** both `host_id` and `server_id` match `^[A-Za-z0-9_-]{1,64}$` (no `:`, no spaces). Empty = legacy.
- **Queue grammar (relay):** `^(code_queue|code_ctrl|result_queue|result_ctrl):[A-Za-z0-9_-]{1,64}(:[A-Za-z0-9_-]{1,64})?$`, plus the four bare bases. At most two `:`-segments.
- **Precondition:** a non-empty `server_id` requires a non-empty `host_id` (a server-addressed batch always has an originating host). Reject otherwise.
- **Back-compat is mandatory:** `server_id == ""` everywhere must reproduce today's single-segment / drain-all behavior; all currently-passing tests must stay green.
- **Stdlib only** on `shim.py` and `relay_client.py` (they ship to the VPS / behind the corporate gateway).
- **Conventional commits**, scoped: `feat(relay|geak|npu): …`. End commit messages with the `Co-Authored-By` trailer.
- Spec: `docs/superpowers/specs/2026-06-25-multi-server-relay-routing-design.md`.

---

### Task 1: Relay grammar — accept an optional second segment

**Files:**
- Modify: `cluster/queue-relay/shim.py:26` (the `_QUEUE_RE` regex)
- Modify: `cluster/queue-relay/tests/test_shim_namespaced_queues.py` (one stale rejection case + add accept/reject cases)

**Interfaces:**
- Consumes: nothing new.
- Produces: `is_allowed_queue(name)` now accepts two-segment code/result queue names (`code_queue:S1:gb10a`) while still rejecting three segments, empty segments, bad chars, and unknown bases. `live_queue_stats()` already reports any allowed queue, so two-segment queues surface in `/stats` automatically.

- [ ] **Step 1: Update the existing test — a two-segment name is now VALID, not rejected**

In `cluster/queue-relay/tests/test_shim_namespaced_queues.py`, the line that currently asserts `code_queue:bad:name` is rejected is now wrong (two valid segments = a server-addressed queue). Replace the `test_is_allowed_queue_rejects_bad` body and extend the accept test:

```python
def test_is_allowed_queue_accepts_bare_and_namespaced():
    shim = load_shim()
    assert shim.is_allowed_queue("code_queue")
    assert shim.is_allowed_queue("result_ctrl")
    assert shim.is_allowed_queue("code_ctrl:gb10a")
    assert shim.is_allowed_queue("result_queue:GB10-b_1")
    assert shim.is_allowed_queue("code_queue:S1:gb10a")        # server-addressed
    assert shim.is_allowed_queue("code_ctrl:srv-1:GB10-b_1")   # both ids, full charset


def test_is_allowed_queue_rejects_bad():
    shim = load_shim()
    assert not shim.is_allowed_queue("evil")
    assert not shim.is_allowed_queue("code_queue:a:b:c")        # three segments
    assert not shim.is_allowed_queue("code_queue:")             # empty 1st segment
    assert not shim.is_allowed_queue("code_queue:S1:")          # empty 2nd segment
    assert not shim.is_allowed_queue("code_queue::a")           # empty 1st, present 2nd
    assert not shim.is_allowed_queue("code_queue:" + "x" * 65)  # 1st too long
    assert not shim.is_allowed_queue("code_queue:S1:" + "x" * 65)  # 2nd too long
    assert not shim.is_allowed_queue("other_queue:gb10a")       # not a known base
    assert not shim.is_allowed_queue("code_queue:bad host")     # space
    assert not shim.is_allowed_queue("code_queue:S1:bad host")  # space in 2nd
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab/cluster/queue-relay/tests && $PY -m pytest test_shim_namespaced_queues.py -v`
Expected: FAIL — `test_is_allowed_queue_accepts_bare_and_namespaced` asserts `code_queue:S1:gb10a` is allowed but the current single-segment regex rejects it.

- [ ] **Step 3: Widen the regex**

In `cluster/queue-relay/shim.py`, change line 26 from:

```python
_QUEUE_RE = re.compile(r"^(code_queue|code_ctrl|result_queue|result_ctrl):[A-Za-z0-9_-]{1,64}$")
```

to:

```python
_QUEUE_RE = re.compile(r"^(code_queue|code_ctrl|result_queue|result_ctrl):[A-Za-z0-9_-]{1,64}(:[A-Za-z0-9_-]{1,64})?$")
```

(The optional `(:[A-Za-z0-9_-]{1,64})?` group adds the `server`/`host` second segment. The `is_allowed_queue` helper and `live_queue_stats` need no change — they already route through this regex.)

- [ ] **Step 4: Run the namespaced + full relay test suite to verify pass**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab/cluster/queue-relay/tests && $PY -m pytest test_shim_namespaced_queues.py test_shim_control_queues.py test_shim_server.py -v`
Expected: PASS (all). The widened regex is a strict superset for one-segment names, so the control/server tests stay green.

- [ ] **Step 5: Commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add cluster/queue-relay/shim.py cluster/queue-relay/tests/test_shim_namespaced_queues.py
git commit -m "$(printf 'feat(relay): accept optional 2nd queue segment for server_id routing\n\nWidens is_allowed_queue to code_queue:{server}:{host}; two valid\nsegments are now allowed, three rejected.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

### Task 2: `relay_batch` — `server_id` on the code side (result side unchanged)

**Files:**
- Modify: `distill/geak/relay_batch.py`
- Modify: `distill/geak/tests/test_relay_batch_namespacing.py`

**Interfaces:**
- Consumes: `relay_batch.q(base, host_id)` (existing, result side); `relay_batch._HOST_ID_RE`.
- Produces:
  - `validate_server_id(server_id) -> str` (same charset as `validate_host_id`; raises `ValueError` on bad).
  - `code_q(base, server_id, host_id) -> str` — `f"{base}:{server_id}:{host_id}"` when `server_id` set, else `f"{base}:{host_id}"` when only `host_id` set, else bare `base`.
  - `commit_batch(relay, db, batch_id, round_k, tasks, host_id="", server_id="")` — enqueues code to `code_q(...)`, manifest carries `host_id` + `server_id`. Raises `ValueError` if `server_id` set with empty `host_id`.
  - `reset_relay_batch(relay, host_id="", server_id="")` — clears that `(server, host)` code channel.
  - `results_ready`/`drain_results` unchanged (host-keyed).

- [ ] **Step 1: Write failing tests for the new helpers + server-addressed commit**

Append to `distill/geak/tests/test_relay_batch_namespacing.py`:

```python
def test_validate_server_id():
    assert relay_batch.validate_server_id("") == ""
    assert relay_batch.validate_server_id("S1") == "S1"
    for bad in ("a:b", "x" * 65, "bad srv", "a/b"):
        with pytest.raises(ValueError):
            relay_batch.validate_server_id(bad)


def test_code_q_three_cases():
    assert relay_batch.code_q("code_queue", "", "") == "code_queue"
    assert relay_batch.code_q("code_queue", "", "gb10a") == "code_queue:gb10a"
    assert relay_batch.code_q("code_queue", "S1", "gb10a") == "code_queue:S1:gb10a"


def test_commit_batch_server_addressed_targets_two_segment_code(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1", "kernel_code": "a"}]
    track_db.create_batch(c, "r0", 0, tasks)
    relay_batch.commit_batch(r, c, "r0", 0, tasks, host_id="gb10a", server_id="S1")
    assert r.q["code_queue:S1:gb10a"][0]["task_id"] == "p1#r0"
    assert r.q["code_ctrl:S1:gb10a"][0]["host_id"] == "gb10a"
    assert r.q["code_ctrl:S1:gb10a"][0]["server_id"] == "S1"
    assert "code_queue:gb10a" not in r.q          # not the legacy one-segment name


def test_commit_batch_rejects_server_without_host(tmp_path):
    r = FakeRelay(); c = track_db.connect(str(tmp_path / "t.db"))
    tasks = [{"task_id": "p1#r0", "problem_id": "p1"}]
    track_db.create_batch(c, "r0", 0, tasks)
    with pytest.raises(ValueError):
        relay_batch.commit_batch(r, c, "r0", 0, tasks, host_id="", server_id="S1")
```

- [ ] **Step 2: Run the new tests to verify they fail**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest distill/geak/tests/test_relay_batch_namespacing.py -v -k "server or code_q"`
Expected: FAIL — `validate_server_id`, `code_q` not defined; `commit_batch` has no `server_id` kwarg.

- [ ] **Step 3: Implement the helpers + thread `server_id` through commit/reset**

In `distill/geak/relay_batch.py`, after `validate_host_id` add `validate_server_id` and `code_q`, and update `commit_batch` + `reset_relay_batch`. The existing `q(base, host_id)` stays for the result side.

```python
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
```

Replace `commit_batch` with:

```python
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
```

Replace `reset_relay_batch` with:

```python
def reset_relay_batch(relay, host_id="", server_id=""):
    """Drain this (server, host) code channel to empty — the per-channel reset primitive."""
    drained = 0
    for base in (CODE_CTRL, CODE_QUEUE):
        while relay.dequeue(code_q(base, server_id, host_id)) is not None:
            drained += 1
    return drained
```

(Leave `results_ready` and `drain_results` exactly as they are — they take `host_id` only.)

- [ ] **Step 4: Run the whole `relay_batch` namespacing + base suites to verify pass**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest distill/geak/tests/test_relay_batch_namespacing.py distill/geak/tests/test_relay_batch.py -v`
Expected: PASS (all). `test_bare_fallback_unchanged` and `test_commit_batch_namespaced_targets_only_host_queues` still pass because `code_q("code_queue","","gb10a") == "code_queue:gb10a"` and `code_q("code_queue","","") == "code_queue"`.

- [ ] **Step 5: Commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add distill/geak/relay_batch.py distill/geak/tests/test_relay_batch_namespacing.py
git commit -m "$(printf 'feat(geak): server_id namespacing in relay_batch (code side; result host-keyed)\n\nAdds validate_server_id + code_q builder; commit_batch/reset_relay_batch\ntake server_id; manifest carries host_id+server_id; server_id requires host_id.\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

### Task 3: `round_driver` — thread `server_id` from ctx into commit

**Files:**
- Modify: `distill/geak/round_driver.py:78-79` (the `commit_batch` call in `generate_and_commit_round`)
- Modify: `distill/geak/tests/test_round_driver.py`

**Interfaces:**
- Consumes: `relay_batch.commit_batch(..., host_id=, server_id=)` (Task 2), `ctx["server_id"]`.
- Produces: `generate_and_commit_round` reads `ctx.get("server_id", "")` and passes it to `commit_batch`. `collect_and_apply_round` is unchanged (result side host-keyed).

- [ ] **Step 1: Write a failing test that a server-addressed ctx commits to the two-segment code channel**

Append to `distill/geak/tests/test_round_driver.py` (it already constructs a `ctx` with a `FakeRelay`; mirror the existing host_id test around line 117 but set `server_id`). If the file lacks a FakeRelay/ctx fixture, copy this self-contained test:

```python
def test_generate_and_commit_round_uses_server_id(tmp_path):
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from geak import round_driver as rd, track_db

    class FakeRelay:
        def __init__(self): self.q = {}
        def enqueue(self, q, i): self.q.setdefault(q, []).append(i); return len(self.q[q])
        def dequeue(self, q, wait=0):
            v = self.q.get(q, []); return v.pop(0) if v else None
        def stats(self): return {k: len(v) for k, v in self.q.items()}

    relay = FakeRelay()
    db = track_db.connect(str(tmp_path / "t.db"))
    ctx = {"db": db, "relay": relay,
           "problems": {"pa": {"problem_id": "pa", "name": "pa", "reference_code": "ref",
                               "entry_point": "Model", "prompt_text": "go"}},
           "ask_fn": lambda m: ("```python\nclass ModelNew: pass\n```", None),
           "retrieve_fn": lambda *a: [], "system": "s", "goal": "correct",
           "state_dir": str(tmp_path / "state"), "host_id": "gb10a", "server_id": "S1"}
    out = rd.generate_and_commit_round(ctx, 0)
    assert out["batch_id"] == "r0"
    assert "code_queue:S1:gb10a" in relay.q       # server-addressed code channel
    assert "code_ctrl:S1:gb10a" in relay.q
    assert "code_queue:gb10a" not in relay.q      # not the legacy one-segment name
```

- [ ] **Step 2: Run it to verify it fails**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest distill/geak/tests/test_round_driver.py::test_generate_and_commit_round_uses_server_id -v`
Expected: FAIL — `commit_batch` is still called without `server_id`, so it enqueues to `code_queue:gb10a` and the `code_queue:S1:gb10a` assertion fails.

- [ ] **Step 3: Pass `ctx["server_id"]` into the commit**

In `distill/geak/round_driver.py`, change the `commit_batch` call in `generate_and_commit_round` (lines 78-79) from:

```python
    manifest = relay_batch.commit_batch(ctx["relay"], db, batch_id, round_k, batch,
                                        host_id=ctx.get("host_id", ""))
```

to:

```python
    manifest = relay_batch.commit_batch(ctx["relay"], db, batch_id, round_k, batch,
                                        host_id=ctx.get("host_id", ""),
                                        server_id=ctx.get("server_id", ""))
```

(No change to `collect_and_apply_round`: it reads `result_ctrl:{host}` / `result_queue:{host}`, which stay host-keyed.)

- [ ] **Step 4: Run the round_driver suite to verify pass**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest distill/geak/tests/test_round_driver.py -v`
Expected: PASS (all). The existing host_id-only test still passes because a missing `ctx["server_id"]` defaults to `""`.

- [ ] **Step 5: Commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add distill/geak/round_driver.py distill/geak/tests/test_round_driver.py
git commit -m "$(printf 'feat(geak): thread ctx[server_id] through round_driver commit\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

### Task 4: CLI + launcher — `--server-id` / `RELAY_SERVER_ID`

**Files:**
- Modify: `distill/geak/run_round_batch.py` (`build_ctx` signature + `main` arg)
- Modify: `distill/geak/run_round_batch.sh` (echo the server id)
- Modify: `distill/geak/tests/test_run_round_batch_cli.py`

**Interfaces:**
- Consumes: `relay_batch.validate_server_id` (Task 2), `round_driver.run_round_batch` (Task 3).
- Produces: `build_ctx(..., server_id="")` sets `ctx["server_id"]`. `main` adds `--server-id` (default env `RELAY_SERVER_ID`, else `""`), validates it, passes it to `build_ctx`.

- [ ] **Step 1: Write failing tests for `build_ctx` server_id wiring**

Append to `distill/geak/tests/test_run_round_batch_cli.py`:

```python
def test_build_ctx_sets_server_id(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"), system="sys", goal="correct",
                        host_id="gb10a", server_id="S1")
    assert ctx["server_id"] == "S1"


def test_build_ctx_defaults_server_id_empty(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"))
    assert ctx["server_id"] == ""
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest distill/geak/tests/test_run_round_batch_cli.py -v -k server_id`
Expected: FAIL — `build_ctx` has no `server_id` parameter / `ctx["server_id"]` KeyError.

- [ ] **Step 3: Add `server_id` to `build_ctx` and a `--server-id` arg to `main`**

In `distill/geak/run_round_batch.py`, change the `build_ctx` signature + returned dict:

```python
def build_ctx(problems_path, db_path, relay, state_dir, system=SYSTEM,
              goal="correct", host_id="", server_id="", ask_fn=_ask_fn, retrieve_fn=retrieve):
```

and in its returned dict add `"server_id": server_id` next to `"host_id": host_id`:

```python
    return {"db": track_db.connect(db_path), "relay": relay, "problems": problems,
            "ask_fn": ask_fn, "retrieve_fn": retrieve_fn, "system": system,
            "goal": goal, "state_dir": state_dir, "host_id": host_id,
            "server_id": server_id}
```

In `main`, add the argument after `--host-id`:

```python
    ap.add_argument("--server-id", default=os.environ.get("RELAY_SERVER_ID", ""),
                    help="target CN verifier id; namespaces the code-side relay queues "
                         "as code_queue:{server}:{host} (empty = legacy single-server). "
                         "Requires --host-id when set.")
```

Then validate it and pass it into `build_ctx`. Change the validation block + `build_ctx` call from:

```python
    from geak.relay_batch import validate_host_id
    validate_host_id(args.host_id)

    os.makedirs(args.out_dir, exist_ok=True)
    ctx = build_ctx(args.problems, os.path.join(args.out_dir, "track.db"),
                    _make_relay(), os.path.join(args.out_dir, "state"), goal=args.goal,
                    host_id=args.host_id)
```

to:

```python
    from geak.relay_batch import validate_host_id, validate_server_id
    validate_host_id(args.host_id)
    validate_server_id(args.server_id)
    if args.server_id and not args.host_id:
        ap.error("--server-id requires --host-id (set RELAY_HOST_ID too)")

    os.makedirs(args.out_dir, exist_ok=True)
    ctx = build_ctx(args.problems, os.path.join(args.out_dir, "track.db"),
                    _make_relay(), os.path.join(args.out_dir, "state"), goal=args.goal,
                    host_id=args.host_id, server_id=args.server_id)
```

- [ ] **Step 4: Add the launcher echo line**

In `distill/geak/run_round_batch.sh`, after the existing `host_id` echo (line 21), add:

```bash
echo "[run-round-batch] server_id=${RELAY_SERVER_ID:-<single-server>}"
```

(No flag-passing change needed: `run_round_batch.py` reads `RELAY_SERVER_ID` as the `--server-id` default, and `setsid nohup` inherits the environment.)

- [ ] **Step 5: Run the CLI test suite to verify pass**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest distill/geak/tests/test_run_round_batch_cli.py -v`
Expected: PASS (all, including the pre-existing host_id tests).

- [ ] **Step 6: Commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add distill/geak/run_round_batch.py distill/geak/run_round_batch.sh distill/geak/tests/test_run_round_batch_cli.py
git commit -m "$(printf 'feat(geak): --server-id / RELAY_SERVER_ID for the round-batch CLI + launcher\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

### Task 5: CN drainer — server-scoped discovery + code-side name builder + inflight path

**Files:**
- Modify: `sandbox/npu-kernelgym/npu_batch_drainer.py` (`_code_q`, `discover_pending_hosts`, `_inflight_path`, `_INFLIGHT_RE`, `_inflight_hosts`)
- Modify: `sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py` (add server-scoped discovery tests)

**Interfaces:**
- Consumes: `relay.stats()`, `d._HOST_ID_RE`.
- Produces:
  - `_code_q(base, server_id, host_id) -> str` (mirrors `relay_batch.code_q`).
  - `discover_pending_hosts(relay, server_id="") -> list[str]` — for `server_id==""`, hosts from bare `code_ctrl` (→`""`) + one-segment `code_ctrl:{host}`, ignoring two-segment names; for `server_id=="S1"`, hosts from `code_ctrl:S1:{host}` only. Sorted.
  - `_inflight_path(server_id, host_id) -> str` — `.npu_drainer_inflight.{server or 'default'}.{host or 'default'}.json`.
  - `_inflight_hosts(server_id="") -> list[str]` — hosts with an inflight file under that server tag.

- [ ] **Step 1: Write failing tests for server-scoped discovery + the new inflight path**

Append to `sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py`:

```python
def _seed_server_host(r, server, host):
    r.enqueue(f"code_queue:{server}:{host}", {"task_id": "p1#r0", "batch_id": "r0"})
    r.enqueue(f"code_ctrl:{server}:{host}", {"batch_id": "r0", "count": 1,
                                             "task_ids": ["p1#r0"], "host_id": host,
                                             "server_id": server})


def test_discover_pending_hosts_scoped_to_server():
    r = FakeRelay()
    _seed_server_host(r, "S1", "gb10a")
    _seed_server_host(r, "S1", "gb10b")
    _seed_server_host(r, "S2", "gb10c")
    _seed_host(r, "legacy")                 # one-segment, belongs to server ""
    assert d.discover_pending_hosts(r, "S1") == ["gb10a", "gb10b"]
    assert d.discover_pending_hosts(r, "S2") == ["gb10c"]
    assert d.discover_pending_hosts(r, "") == ["legacy"]   # legacy ignores two-segment


def test_code_q_and_inflight_path():
    assert d._code_q("code_queue", "", "") == "code_queue"
    assert d._code_q("code_queue", "", "gb10a") == "code_queue:gb10a"
    assert d._code_q("code_queue", "S1", "gb10a") == "code_queue:S1:gb10a"
    p = d._inflight_path("S1", "gb10a")
    assert p.endswith(".npu_drainer_inflight.S1.gb10a.json")
    p0 = d._inflight_path("", "")
    assert p0.endswith(".npu_drainer_inflight.default.default.json")
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py -v -k "scoped or code_q"`
Expected: FAIL — `_code_q` undefined; `discover_pending_hosts` takes no `server_id`; `_inflight_path` takes one arg.

- [ ] **Step 3: Add `_code_q`, scope discovery, and re-key the inflight path**

In `sandbox/npu-kernelgym/npu_batch_drainer.py`:

(a) After the existing `_q` helper, add `_code_q`:

```python
def _code_q(base, server_id, host_id):
    if server_id:
        return f"{base}:{server_id}:{host_id}"
    if host_id:
        return f"{base}:{host_id}"
    return base
```

(b) Replace `_inflight_path` and `_INFLIGHT_RE` and `_inflight_hosts` with the two-tag form:

```python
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
```

(c) Replace `discover_pending_hosts` with the server-scoped version:

```python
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
```

(Leave the legacy `INFLIGHT` constant and `_q` as-is for now; `drain_once`/`drain_host_once` are updated in Task 6.)

- [ ] **Step 4: Run the discovery + existing multihost tests to verify pass**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py -v -k "discover or code_q"`
Expected: PASS. The pre-existing `test_discover_pending_hosts` (`["", "gb10a", "gb10b"]`) and `test_discover_pending_hosts_ignores_malformed` (`["gb10a"]`) still pass: `code_ctrl:bad:name` is now a valid two-segment queue but is ignored by the `server_id==""` branch, giving the same result.

- [ ] **Step 5: Commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add sandbox/npu-kernelgym/npu_batch_drainer.py sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py
git commit -m "$(printf 'feat(npu): server-scoped host discovery + code_q + per-(server,host) inflight path\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

### Task 6: CN drainer — server-parameterized drain, provenance tag, None-guard, env wiring

**Files:**
- Modify: `sandbox/npu-kernelgym/npu_batch_drainer.py` (`drain_host_once`, `drain_all`, `drain_once`, `main`)
- Modify: `sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py` (server-addressed drain + headline mesh test)
- Modify: `cluster/queue-relay/run_npu_drainer.sh` (export `RELAY_SERVER_ID`)
- Modify: `cluster/queue-relay/.relay.env.example` (document `RELAY_SERVER_ID`)

**Interfaces:**
- Consumes: `_code_q`, `discover_pending_hosts(relay, server_id)`, `_inflight_path(server_id, host_id)`, `_inflight_hosts(server_id)` (Task 5); `relay_batch`/`round_driver` server_id support (Tasks 2-3).
- Produces:
  - `drain_host_once(relay, host_id="", server_id="", pending_dir=None, verify_fn=verify_task, inflight_path=None)` — reads `_code_q(code_*, server, host)`, writes `result_queue:{host}` / `result_ctrl:{host}` (host-keyed), tags each item with `host_id` **and** `server_id`; returns `{"status":"idle", "host":host}` if the manifest dequeues `None`.
  - `drain_all(relay, server_id="", pending_dir=None, verify_fn=verify_task)` — flush, resume this server's inflight, drain this server's discovered hosts.
  - `main()` reads `RELAY_SERVER_ID` from env, validates it, passes it to `drain_all`.

- [ ] **Step 1: Write failing tests — server-addressed drain routes home + None-manifest guard + mesh**

Append to `sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py`:

```python
def test_drain_all_for_server_routes_home_by_host(tmp_path):
    r = FakeRelay()
    _seed_server_host(r, "S1", "gb10a")
    _seed_server_host(r, "S1", "gb10b")
    _seed_server_host(r, "S2", "gb10c")     # another server's work — must be untouched
    out = d.drain_all(r, server_id="S1", pending_dir=str(tmp_path / "p"),
                      verify_fn=_fake_verify)
    assert r.q["result_queue:gb10a"][0]["task_id"] == "p1#r0"
    assert r.q["result_queue:gb10b"][0]["task_id"] == "p1#r0"
    assert r.q["result_queue:gb10a"][0]["server_id"] == "S1"     # provenance tag
    assert "result_queue:gb10c" not in r.q                       # S2's host not served
    assert r.q.get("code_ctrl:S2:gb10c")                         # S2's batch still queued
    assert out["gb10a"]["status"] == "drained" and out["gb10b"]["status"] == "drained"


def test_drain_host_once_none_manifest_is_idle(tmp_path):
    """Stats says pending but the manifest is already gone (duplicate server_id race):
    bail as idle, do not crash on manifest['count']."""
    class StaleRelay(FakeRelay):
        def stats(self):                     # claims a batch exists...
            return {"code_ctrl:S1:gb10a": 1}
        def dequeue(self, queue, wait=0):    # ...but the manifest is already gone
            return None
    out = d.drain_host_once(StaleRelay(), "gb10a", "S1",
                            pending_dir=str(tmp_path / "p"),
                            inflight_path=str(tmp_path / "if.json"),
                            verify_fn=_fake_verify)
    assert out["status"] == "idle"


def test_headline_two_servers_no_cross_pickup(tmp_path):
    """Hosts a,b address S1; host c addresses S2. Each server's drain serves only
    its hosts; each host's collect applies only its own verdict."""
    from geak import round_driver as rd, track_db

    relay = FakeRelay()

    def _ctx(host, server, prob_id):
        db = track_db.connect(str(tmp_path / f"{host}.db"))
        return {"db": db, "relay": relay, "problems": {prob_id: {
                    "problem_id": prob_id, "name": prob_id, "reference_code": "ref",
                    "entry_point": "Model", "prompt_text": "go"}},
                "ask_fn": lambda m: ("```python\nclass ModelNew: pass\n```", None),
                "retrieve_fn": lambda *a: [], "system": "s", "goal": "correct",
                "state_dir": str(tmp_path / f"state_{host}"),
                "host_id": host, "server_id": server}

    ca = _ctx("gb10a", "S1", "pa")
    cb = _ctx("gb10b", "S1", "pb")
    cc = _ctx("gb10c", "S2", "pc")
    rd.generate_and_commit_round(ca, 0)
    rd.generate_and_commit_round(cb, 0)
    rd.generate_and_commit_round(cc, 0)
    vf = lambda t: {"task_id": t["task_id"], "batch_id": t.get("batch_id"),
                    "correct": True, "ast_compliant": True, "speedup": 1.0}
    d.drain_all(relay, server_id="S1", pending_dir=str(tmp_path / "p1"), verify_fn=vf)
    d.drain_all(relay, server_id="S2", pending_dir=str(tmp_path / "p2"), verify_fn=vf)
    ra = rd.collect_and_apply_round(ca, 0, "r0")
    rb = rd.collect_and_apply_round(cb, 0, "r0")
    rc_ = rd.collect_and_apply_round(cc, 0, "r0")
    assert ra["verified"] == 1 and ra["lost"] == []
    assert rb["verified"] == 1 and rb["lost"] == []
    assert rc_["verified"] == 1 and rc_["lost"] == []
    assert track_db.open_problems(ca["db"]) == []
    assert track_db.open_problems(cb["db"]) == []
    assert track_db.open_problems(cc["db"]) == []
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py -v -k "for_server or none_manifest or two_servers"`
Expected: FAIL — `drain_all`/`drain_host_once` take no `server_id`; no `server_id` provenance tag; `None` manifest raises `TypeError`.

- [ ] **Step 3: Parameterize `drain_host_once`/`drain_all`/`drain_once`/`main` by `server_id`**

In `sandbox/npu-kernelgym/npu_batch_drainer.py`, replace `drain_host_once`:

```python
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
```

Replace `drain_once` (legacy single-host wrapper) to pass through the new signature:

```python
def drain_once(relay, pending_dir=None, verify_fn=verify_task, inflight_path=INFLIGHT):
    """Single-host/server (legacy) entry: flush then drain the bare-name channel."""
    pending_dir = pending_dir or default_pending_dir()
    _flush_pending(relay, pending_dir)
    out = drain_host_once(relay, "", "", pending_dir=pending_dir, verify_fn=verify_fn,
                          inflight_path=inflight_path)
    out.pop("host", None)
    return out
```

Replace `drain_all`:

```python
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
```

Replace `main` to read the server identity from the environment:

```python
def main():
    relay = make_relay_from_env()
    server_id = os.environ.get("RELAY_SERVER_ID", "")
    if server_id and not _HOST_ID_RE.match(server_id):
        raise SystemExit(f"invalid RELAY_SERVER_ID {server_id!r}: must match [A-Za-z0-9_-]{{1,64}}")
    out = drain_all(relay, server_id=server_id)
    print(f"[npu-drainer] server={server_id or '<legacy>'} {out}", flush=True)
```

- [ ] **Step 4: Run the full drainer suite to verify pass**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && $PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer.py -v`
Expected: PASS (all). The legacy single-host tests (`drain_once`, `drain_all` with default `server_id=""`) and the original two-host headline test stay green because `server_id=""` reproduces the old code path.

- [ ] **Step 5: Wire the env var into the CN launcher + example**

In `cluster/queue-relay/run_npu_drainer.sh`, after the line `source "$RELAY_DIR/.relay.env"` and the existing `export PYTHONPATH ...` / `export RELAY_URL RELAY_TOKEN` block (around line 27-28), add `RELAY_SERVER_ID` to the export so the drainer's `main()` sees it:

```bash
export RELAY_URL RELAY_TOKEN
export RELAY_SERVER_ID="${RELAY_SERVER_ID:-}"
```

In `cluster/queue-relay/.relay.env.example`, after the `RELAY_TOKEN` line, add:

```bash
# Optional: this CN verifier's identity. When set, this drainer ONLY drains
# batches addressed to it (code_ctrl:{RELAY_SERVER_ID}:*) and ignores other
# servers' work on the shared relay. Leave empty for legacy single-server mode.
# Must match [A-Za-z0-9_-]{1,64} and be unique per CN server.
export RELAY_SERVER_ID=""
```

- [ ] **Step 6: Sanity-check the launcher parses (no batch waiting → no crash)**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && bash -n cluster/queue-relay/run_npu_drainer.sh && echo "syntax-ok"`
Expected: `syntax-ok` (a full run needs the relay + proxy; this just verifies the shell edit parses).

- [ ] **Step 7: Commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add sandbox/npu-kernelgym/npu_batch_drainer.py sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py cluster/queue-relay/run_npu_drainer.sh cluster/queue-relay/.relay.env.example
git commit -m "$(printf 'feat(npu): server-scoped drain_all + provenance tag + None-manifest guard + RELAY_SERVER_ID\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

### Task 7: Docs — multi-server usage

**Files:**
- Modify: `docs/round-batch-pipeline-usage.md` (new "Multiple CN verifiers" subsection after §8a)
- Modify: `docs/distributed-inference-verification.md` (note the server_id routing layer)
- Modify: `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md` (`RELAY_SERVER_ID` in `.relay.env`)

**Interfaces:**
- Consumes: the landed behavior from Tasks 1-6.
- Produces: operator docs. No code; no test (docs task).

- [ ] **Step 1: Add the "Multiple CN verifiers" section to the usage manual**

In `docs/round-batch-pipeline-usage.md`, after section `## 8a. Running multiple generators (multi-host fan-in)`, add:

````markdown
## 8b. Running multiple CN verifiers (server_id routing)

Several independent CN verifier servers can share one relay. Each batch is *addressed*
host → server: the generator sets `RELAY_SERVER_ID` to the **target** verifier, which
namespaces the code-side queues `code_queue:{server}:{host}` (results still route home by
`host_id`). Each CN drainer sets `RELAY_SERVER_ID` to its **own identity** and drains only
`code_ctrl:{its server}:*` — it never touches another server's work.

```bash
# GB10 host "a", sending its batches to verifier "S1"
RELAY_HOST_ID=gb10a RELAY_SERVER_ID=S1 OPUS_URL=http://127.0.0.1:8001 \
RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<token> \
  bash geak/run_round_batch.sh problems/problems_npu_conv.jsonl results/run_a 2 5

# CN verifier "S1" (.relay.env sets RELAY_SERVER_ID=S1); the cron drainer is unchanged:
#   */3 * * * * /path/to/drkernel-lab/cluster/queue-relay/run_npu_drainer.sh >> drainer.log 2>&1
# CN verifier "S2" runs the same drainer with RELAY_SERVER_ID=S2 in its own .relay.env.
```

Rules: setting `RELAY_SERVER_ID` on a host **requires** `RELAY_HOST_ID` too. `server_id`
matches `[A-Za-z0-9_-]{1,64}` and must be unique per CN server. Omitting `RELAY_SERVER_ID`
everywhere is legacy single-server mode (bare/one-segment queues) — unchanged. One physical CN
server per `server_id` (the manifest claim is uncontended); a server that dies mid-batch
recovers from its local inflight file on its next cron tick, with the GB10 `--round-timeout`
regeneration as the backstop. The relay must be redeployed once
(`bash cluster/queue-relay/deploy.sh`) to accept the two-segment queues.
````

- [ ] **Step 2: Note the routing layer in the verification design doc**

In `docs/distributed-inference-verification.md`, add a short note where it discusses the queue model (search for `code_queue` / `host_id`), e.g. a sentence:

```markdown
> **Multi-server (2026-06-25):** the code-side queues carry an optional `server_id` segment
> (`code_queue:{server_id}:{host_id}`) so multiple CN verifiers can share one relay; each
> drainer scopes to `code_ctrl:{its server_id}:*` and results still route home by `host_id`.
> See `docs/superpowers/specs/2026-06-25-multi-server-relay-routing-design.md`.
```

- [ ] **Step 3: Document `RELAY_SERVER_ID` in the China runbook**

In `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md`, in section `## 1. 每次连接前` (or where `.relay_env` contents are described), add a line noting the optional identity:

```markdown
> 多验证服务器(共享同一中继)时,在 `.relay.env` 里设 `export RELAY_SERVER_ID='S1'`(本机验证端的唯一标识,
> 匹配 `[A-Za-z0-9_-]{1,64}`)。设了之后本机只排空发给它的批次(`code_ctrl:{RELAY_SERVER_ID}:*`),
> 不会动别的服务器的任务。留空 = 旧的单服务器模式。
```

- [ ] **Step 4: Commit**

```bash
cd /home/yubaifeng/e84381970/drkernel-lab
git add docs/round-batch-pipeline-usage.md docs/distributed-inference-verification.md cluster/queue-relay/CHINA_SERVER_RUNBOOK.md
git commit -m "$(printf 'docs: multi-server (RELAY_SERVER_ID) routing for the batch pipeline\n\nCo-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>')"
```

---

### Task 8: Full regression sweep

**Files:** none (verification only).

- [ ] **Step 1: Run every touched test module together**

Run:
```bash
cd /home/yubaifeng/e84381970/drkernel-lab
$PY -m pytest \
  distill/geak/tests/test_relay_batch_namespacing.py \
  distill/geak/tests/test_relay_batch.py \
  distill/geak/tests/test_round_driver.py \
  distill/geak/tests/test_run_round_batch_cli.py \
  sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer.py \
  sandbox/npu-kernelgym/npu_verify/tests/test_batch_drainer_multihost.py -v
$PY -m pytest cluster/queue-relay/tests/ -v
```
Expected: PASS (all). No regressions in the single-host/single-server paths.

- [ ] **Step 2: Confirm the working tree is clean and all commits landed**

Run: `cd /home/yubaifeng/e84381970/drkernel-lab && git status --short && git log --oneline -8`
Expected: clean working tree; the Task 1-7 commits present.

---

## Self-Review

**1. Spec coverage** (each §-requirement → task):
- §4 relay grammar widening → **Task 1**.
- §5 `code_q` + `validate_server_id` + `commit_batch`/`reset_relay_batch` server_id + precondition → **Task 2**; `ctx["server_id"]` thread → **Task 3**; `--server-id`/`RELAY_SERVER_ID` → **Task 4**.
- §6 `discover_pending_hosts(server_id)` + `drain_host_once`/`drain_all` server param + per-(server,host) inflight + provenance tag + `run_npu_drainer.sh` env → **Tasks 5-6**.
- §7 None-manifest guard, host-routed flush unchanged, orphan-safe collect unchanged → **Task 6** (guard) + relied-on existing behavior.
- §9 tests: relay accept/reject, relay_batch round-trip + fallback + precondition, round_driver, drainer discovery/drain/inflight/None-guard, headline mesh → distributed across **Tasks 1-6**; regression sweep → **Task 8**.
- §11 docs → **Task 7**.

**2. Placeholder scan:** No TBD/TODO/"handle edge cases"/"similar to". Every code step shows full code; every test step shows full assertions. ✓

**3. Type consistency:** `code_q`/`_code_q` have identical 3-arg signatures and identical 3-case logic across `relay_batch.py` and `npu_batch_drainer.py`. `commit_batch(..., host_id="", server_id="")`, `drain_host_once(relay, host_id="", server_id="", ...)`, `drain_all(relay, server_id="", ...)`, `discover_pending_hosts(relay, server_id="")`, `_inflight_path(server_id, host_id)`, `_inflight_hosts(server_id="")` — all referenced consistently between the task that defines them and the tasks/tests that call them. The manifest gains `host_id` + `server_id` fields (Task 2) and the drainer reads `manifest.get("count")`/`manifest.get("task_ids")`/`manifest.get("batch_id")` (unchanged). ✓

**Back-compat invariant checked:** every new parameter defaults to `""`; `server_id==""` ⇒ `code_q`/`_code_q` collapse to the legacy one-segment (or bare) names and `discover_pending_hosts` matches only one-segment/bare — so all pre-existing tests in Tasks 1-6 stay green without modification (only the one stale relay rejection line in Task 1 changes).
