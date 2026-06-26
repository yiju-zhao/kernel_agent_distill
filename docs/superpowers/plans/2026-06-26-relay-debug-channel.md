# Relay diagnostic-command channel — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the GB10 side (driven by Claude via Bash) a way to pull a fixed, whitelisted set of diagnostics from a specific CN verifier over the existing queue relay, so the batch pipeline can be debugged without manual copy-paste.

**Architecture:** Add two queues (`debug_q`, `debug_resp`) to the relay whitelist. GB10 runs `relay_debug.py` (a stdlib CLI) which enqueues a diagnostic request and polls for the matching response. The CN partner starts an on-demand, bounded-TTL `relay_debug_responder.py` that dequeues requests, runs the whitelisted diagnostic, and enqueues the result. Each diagnostic is a fixed function — nothing from the wire reaches a shell.

**Tech Stack:** Python 3.10 stdlib only (`urllib`, `ssl`, `sqlite3`, `subprocess`, `argparse`), bash wrapper, pytest.

**Spec:** `docs/superpowers/specs/2026-06-26-relay-debug-channel-design.md`

## Global Constraints

- **Stdlib only** on both the GB10 CLI and the CN responder (no third-party deps).
- **No wire data reaches a shell** — `req["diag"]` only *selects* a function; every subprocess call is fixed argv (no `shell=True`, no interpolation of request fields).
- **Token never echoed** — `config` returns a `sha256[:12]` fingerprint only.
- Queue names: `debug_q` / `debug_resp`, optionally namespaced `debug_q:{server_id}` (one segment).
- `server_id` matches `[A-Za-z0-9_-]{1,64}` (reuse the drainer's regex/validation).
- Responder TTL default **1200s**, override via `DEBUG_RESPONDER_TTL`.
- GB10 test runner: `PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10` → `$PY -m pytest <path> -v`.
- CN repo checkout: `/home/a00652497/bruce/rl4kernel/kernel_agent_distill` (user `a00652497`); wrapper scripts derive `REPO` from their own location.

---

### Task 1: Relay whitelist — accept `debug_q` / `debug_resp`

**Files:**
- Modify: `cluster/queue-relay/shim.py:23` (`ALLOWED_QUEUES`) and `:26` (`_QUEUE_RE`)
- Test: `cluster/queue-relay/tests/test_shim_namespaced_queues.py` (extend)

**Interfaces:**
- Consumes: existing `shim.is_allowed_queue(name) -> bool`.
- Produces: `is_allowed_queue` additionally accepts `debug_q`, `debug_resp`, and their `:{server_id}` forms.

- [ ] **Step 1: Write the failing test**

Append to `cluster/queue-relay/tests/test_shim_namespaced_queues.py`:

```python
def test_debug_queues_allowed():
    from shim import is_allowed_queue
    assert is_allowed_queue("debug_q")
    assert is_allowed_queue("debug_resp")
    assert is_allowed_queue("debug_q:S1")
    assert is_allowed_queue("debug_resp:S1")
    assert not is_allowed_queue("debug_q:bad id")   # space -> rejected
    assert not is_allowed_queue("debug_nope")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest cluster/queue-relay/tests/test_shim_namespaced_queues.py::test_debug_queues_allowed -v`
Expected: FAIL (`debug_q` not allowed).

- [ ] **Step 3: Implement the minimal change**

In `cluster/queue-relay/shim.py`, line 23:

```python
ALLOWED_QUEUES = {"code_queue", "result_queue", "code_ctrl", "result_ctrl",
                  "debug_q", "debug_resp"}
```

Line 26:

```python
_QUEUE_RE = re.compile(r"^(code_queue|code_ctrl|result_queue|result_ctrl|debug_q|debug_resp):[A-Za-z0-9_-]{1,64}(:[A-Za-z0-9_-]{1,64})?$")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -m pytest cluster/queue-relay/tests/test_shim_namespaced_queues.py cluster/queue-relay/tests/test_shim_control_queues.py -v`
Expected: PASS (new test + existing control-queue tests still green).

- [ ] **Step 5: Commit**

```bash
git add cluster/queue-relay/shim.py cluster/queue-relay/tests/test_shim_namespaced_queues.py
git commit -m "feat(relay): whitelist debug_q/debug_resp queues for the diagnostic channel"
```

---

### Task 2: GB10 CLI — `relay_debug.py`

**Files:**
- Create: `cluster/queue-relay/relay_debug.py`
- Test: `cluster/queue-relay/tests/test_relay_debug.py`

**Interfaces:**
- Consumes: `relay_client.Relay` (enqueue/dequeue/health/stats).
- Produces:
  - `_qname(base: str, server_id: str) -> str`
  - `poll_for_response(relay, resp_q: str, req_id: str, deadline: float, dequeue_wait: int = 25, now=time.time) -> dict | None`
  - `request_diag(relay, diag: str, server_id: str = "", wait: float = 120, gen_req_id=<hex8>, now=time.time) -> dict | None`
  - CLI: `run|request|poll|ping` with `--server-id`, `--wait`.

- [ ] **Step 1: Write the failing tests**

Create `cluster/queue-relay/tests/test_relay_debug.py`:

```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import relay_debug as rd


class FakeRelay:
    """In-memory relay: queues are name -> list (FIFO)."""
    def __init__(self, queues=None):
        self.queues = {k: list(v) for k, v in (queues or {}).items()}
        self.enqueued = []

    def enqueue(self, q, item):
        self.queues.setdefault(q, []).append(item)
        self.enqueued.append((q, item))

    def dequeue(self, q, wait=0):
        lst = self.queues.get(q) or []
        return lst.pop(0) if lst else None


def test_qname():
    assert rd._qname("debug_q", "") == "debug_q"
    assert rd._qname("debug_q", "S1") == "debug_q:S1"


def test_poll_matches_req_id():
    relay = FakeRelay({"debug_resp": [{"req_id": "X", "ok": True}]})
    out = rd.poll_for_response(relay, "debug_resp", "X", deadline=100, now=lambda: 0)
    assert out["req_id"] == "X"


def test_poll_skips_stale():
    relay = FakeRelay({"debug_resp": [{"req_id": "OLD"}, {"req_id": "X", "ok": True}]})
    out = rd.poll_for_response(relay, "debug_resp", "X", deadline=100, now=lambda: 0)
    assert out["req_id"] == "X"


def test_poll_times_out():
    relay = FakeRelay({"debug_resp": []})
    ticks = iter([0, 50, 200])
    out = rd.poll_for_response(relay, "debug_resp", "X", deadline=100,
                              now=lambda: next(ticks))
    assert out is None


def test_request_diag_round_trip():
    relay = FakeRelay({"debug_resp:S1": [{"req_id": "FIXED", "diag": "config", "ok": True}]})
    out = rd.request_diag(relay, "config", server_id="S1", wait=120,
                          gen_req_id=lambda: "FIXED", now=lambda: 0)
    assert out["req_id"] == "FIXED"
    # request landed on the server-namespaced code queue
    assert relay.enqueued[0][0] == "debug_q:S1"
    assert relay.enqueued[0][1]["diag"] == "config"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest cluster/queue-relay/tests/test_relay_debug.py -v`
Expected: FAIL (`No module named relay_debug`).

- [ ] **Step 3: Implement `relay_debug.py`**

Create `cluster/queue-relay/relay_debug.py`:

```python
#!/usr/bin/env python3
"""GB10-side CLI for the relay diagnostic channel (stdlib only).

Enqueues a whitelisted diagnostic request to debug_q[:server_id] and polls
debug_resp[:server_id] for the response with the matching req_id. The CN side
must be running relay_debug_responder.py for any of this to answer.

CLI:
    RELAY_TOKEN=... python relay_debug.py run stats --server-id S1
    RELAY_TOKEN=... python relay_debug.py run drain-dryrun --server-id S1 --wait 180
    RELAY_TOKEN=... python relay_debug.py request config --server-id S1
    RELAY_TOKEN=... python relay_debug.py poll --server-id S1 --wait 25
    RELAY_TOKEN=... python relay_debug.py ping --server-id S1
"""
import argparse
import json
import os
import secrets
import sys
import time

from relay_client import Relay

DIAGS = ["config", "stats", "gitrev", "sandbox", "proxy",
         "drainer-log", "cron", "inflight", "drain-dryrun"]


def _qname(base, server_id):
    return base if not server_id else f"{base}:{server_id}"


def _new_req_id():
    return secrets.token_hex(8)


def poll_for_response(relay, resp_q, req_id, deadline, dequeue_wait=25, now=time.time):
    """Dequeue resp_q until a response with req_id arrives or deadline passes.
    Responses with a different req_id (stale, from another session) are dropped."""
    while True:
        if now() >= deadline:
            return None
        item = relay.dequeue(resp_q, wait=dequeue_wait)
        if item is not None and item.get("req_id") == req_id:
            return item


def request_diag(relay, diag, server_id="", wait=120, gen_req_id=_new_req_id, now=time.time):
    req_id = gen_req_id()
    relay.enqueue(_qname("debug_q", server_id),
                  {"req_id": req_id, "diag": diag, "ts": now()})
    return poll_for_response(relay, _qname("debug_resp", server_id), req_id,
                             now() + wait, now=now)


def _relay_from_env():
    url = os.environ.get("RELAY_URL", "https://47.76.103.20")
    token = os.environ.get("RELAY_TOKEN", "")
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    return Relay(url, token, proxy=proxy, timeout=140)


def _cli(argv=None):
    p = argparse.ArgumentParser(prog="relay_debug.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "request"):
        sp = sub.add_parser(name)
        sp.add_argument("diag", choices=DIAGS)
        sp.add_argument("--server-id", default=os.environ.get("RELAY_SERVER_ID", ""))
        sp.add_argument("--wait", type=float, default=120)
    sp = sub.add_parser("poll")
    sp.add_argument("--server-id", default=os.environ.get("RELAY_SERVER_ID", ""))
    sp.add_argument("--wait", type=float, default=25)
    sp = sub.add_parser("ping")
    sp.add_argument("--server-id", default=os.environ.get("RELAY_SERVER_ID", ""))
    args = p.parse_args(argv)

    relay = _relay_from_env()
    if args.cmd == "run":
        out = request_diag(relay, args.diag, args.server_id, wait=args.wait)
        if out is None:
            print(f"no response in {args.wait:g}s — is the CN responder running?",
                  file=sys.stderr)
            return 1
        print(json.dumps(out, indent=2))
        return 0
    if args.cmd == "request":
        req_id = _new_req_id()
        relay.enqueue(_qname("debug_q", args.server_id),
                      {"req_id": req_id, "diag": args.diag, "ts": time.time()})
        print(req_id)
        return 0
    if args.cmd == "poll":
        item = relay.dequeue(_qname("debug_resp", args.server_id), wait=args.wait)
        print(json.dumps(item, indent=2) if item is not None else "null")
        return 0
    if args.cmd == "ping":
        out = request_diag(relay, "config", args.server_id, wait=15)
        print("alive" if out else "no responder")
        return 0 if out else 1
    return 2


if __name__ == "__main__":
    sys.exit(_cli())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -m pytest cluster/queue-relay/tests/test_relay_debug.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add cluster/queue-relay/relay_debug.py cluster/queue-relay/tests/test_relay_debug.py
git commit -m "feat(relay): GB10 relay_debug.py CLI (request/poll/run/ping over the debug channel)"
```

---

### Task 3: CN responder — diagnostics + dispatch

**Files:**
- Create: `sandbox/npu-kernelgym/relay_debug_responder.py`
- Test: `sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py`

**Interfaces:**
- Consumes (lazily, only inside `drain-dryrun`): `npu_batch_drainer.discover_pending_hosts`, `npu_batch_drainer._code_q`.
- Produces:
  - `Ctx` (container of injectable primitives — see code).
  - `DIAGNOSTICS: dict[str, callable]` — the 9 whitelisted diags.
  - `run_diag(name: str, ctx: Ctx) -> dict` → `{"ok": bool, "output": ...}` or `{"ok": False, "error": ...}`.
  - `handle_request(req: dict, ctx: Ctx) -> dict` → adds `req_id`/`server_id`/`diag`/`ts`.

- [ ] **Step 1: Write the failing tests**

Create `sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py`:

```python
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import relay_debug_responder as rdr


class FakeRelay:
    def __init__(self, stats=None):
        self._stats = stats or {}
    def stats(self):
        return dict(self._stats)
    def health(self):
        return {"ok": True}


def _ctx(**kw):
    base = dict(relay=FakeRelay(), server_id="S1", repo="/repo", here="/repo/sandbox",
                sandbox_url="http://localhost:6999", drainer_log="/no/such/log",
                token="secrettoken", relay_url="https://r", relay_env_path="/x/.relay.env")
    base.update(kw)
    return rdr.Ctx(**base)


def test_unknown_diag():
    res = rdr.run_diag("nope", _ctx())
    assert res["ok"] is False and "unknown" in res["error"]


def test_config_shape_no_plaintext_token():
    res = rdr.run_diag("config", _ctx())
    assert res["ok"] is True
    out = res["output"]
    assert out["server_id"] == "S1"
    assert out["token_fp"] != "secrettoken"     # fingerprint, not plaintext
    assert len(out["token_fp"]) == 12


def test_diag_exception_is_caught():
    def boom(argv, timeout=15):
        raise RuntimeError("git missing")
    res = rdr.run_diag("gitrev", _ctx(run_cmd=boom))
    assert res["ok"] is False and "git missing" in res["error"]


def test_drain_dryrun_uses_injected_discovery():
    relay = FakeRelay(stats={"code_ctrl:S1:h1": 1, "code_queue:S1:h1": 3})
    ctx = _ctx(relay=relay,
               discover_hosts=lambda r, sid: ["h1"],
               code_q=lambda base, sid, h: f"{base}:{sid}:{h}")
    res = rdr.run_diag("drain-dryrun", ctx)
    assert res["ok"] is True
    plan = res["output"]["plan"][0]
    assert plan["code_queue"] == "code_queue:S1:h1"
    assert plan["code_queue_depth"] == 3
    assert plan["code_ctrl_depth"] == 1


def test_handle_request_wraps_metadata():
    resp = rdr.handle_request({"req_id": "R1", "diag": "config"}, _ctx())
    assert resp["req_id"] == "R1"
    assert resp["server_id"] == "S1"
    assert resp["diag"] == "config"
    assert resp["ok"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `$PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py -v`
Expected: FAIL (`No module named relay_debug_responder`).

- [ ] **Step 3: Implement the diagnostics half of `relay_debug_responder.py`**

Create `sandbox/npu-kernelgym/relay_debug_responder.py`:

```python
#!/usr/bin/env python3
"""CN-side on-demand diagnostic responder for the relay debug channel.

The partner starts this when we debug (see cluster/queue-relay/run_debug_responder.sh).
It dequeues whitelisted diagnostic requests from debug_q[:server_id], runs a FIXED
function per diag (nothing from the wire reaches a shell), and enqueues the result to
debug_resp[:server_id]. Bounded TTL, single-instance. Debug-only — no verify logic.
"""
import hashlib
import json
import os
import platform
import re
import socket
import ssl
import subprocess
import time
import traceback
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
_SERVER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_INFLIGHT_RE = re.compile(r"^\.npu_drainer_inflight\..*\.json$")


def _qname(base, server_id):
    return base if not server_id else f"{base}:{server_id}"


def _run_cmd(argv, timeout=15):
    p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _http_get(url, timeout=8):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.status, r.read(2048).decode("utf-8", "replace")


def _read_tail(path, n=40):
    with open(path, "r", errors="replace") as fh:
        return "".join(fh.readlines()[-n:])


def _real_discover_hosts(relay, server_id):
    from npu_batch_drainer import discover_pending_hosts
    return discover_pending_hosts(relay, server_id)


def _real_code_q(base, server_id, host):
    from npu_batch_drainer import _code_q
    return _code_q(base, server_id, host)


class Ctx:
    def __init__(self, relay, server_id="", repo=HERE, here=HERE,
                 sandbox_url="http://localhost:6999", drainer_log="",
                 token="", relay_url="", relay_env_path="",
                 run_cmd=_run_cmd, http_get=_http_get,
                 discover_hosts=_real_discover_hosts, code_q=_real_code_q):
        self.relay = relay
        self.server_id = server_id
        self.repo = repo
        self.here = here
        self.sandbox_url = sandbox_url
        self.drainer_log = drainer_log
        self.token = token
        self.relay_url = relay_url
        self.relay_env_path = relay_env_path
        self.run_cmd = run_cmd
        self.http_get = http_get
        self.discover_hosts = discover_hosts
        self.code_q = code_q


def _diag_config(ctx):
    fp = hashlib.sha256(ctx.token.encode()).hexdigest()[:12] if ctx.token else "<unset>"
    return {"relay_url": ctx.relay_url, "server_id": ctx.server_id or "<legacy>",
            "token_fp": fp, "relay_env": ctx.relay_env_path,
            "sandbox_url": ctx.sandbox_url, "drainer_log": ctx.drainer_log,
            "python": platform.python_version(), "hostname": socket.gethostname(),
            "here": ctx.here, "repo": ctx.repo}


def _diag_stats(ctx):
    return ctx.relay.stats()


def _diag_gitrev(ctx):
    rc, head = ctx.run_cmd(["git", "-C", ctx.repo, "rev-parse", "--short", "HEAD"])
    _, branch = ctx.run_cmd(["git", "-C", ctx.repo, "rev-parse", "--abbrev-ref", "HEAD"])
    _, when = ctx.run_cmd(["git", "-C", ctx.repo, "log", "-1", "--format=%cs"])
    _, dirty = ctx.run_cmd(["git", "-C", ctx.repo, "status", "--porcelain"])
    return {"rc": rc, "head": head.strip(), "branch": branch.strip(),
            "last_commit_date": when.strip(),
            "dirty_files": len([l for l in dirty.splitlines() if l.strip()])}


def _diag_sandbox(ctx):
    url = ctx.sandbox_url.rstrip("/") + "/health"
    try:
        status, body = ctx.http_get(url)
        return {"url": url, "status": status, "body": body, "up": True}
    except Exception as e:
        return {"url": url, "error": str(e), "up": False}


def _diag_proxy(ctx):
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or ""
    out = {"https_proxy": proxy.split("@")[-1] if proxy else "<unset>"}
    try:
        out["relay_health"] = ctx.relay.health()
    except Exception as e:
        out["relay_health_error"] = str(e)
    return out


def _diag_drainer_log(ctx):
    try:
        return {"path": ctx.drainer_log, "tail": _read_tail(ctx.drainer_log, 40)}
    except OSError as e:
        return {"path": ctx.drainer_log, "error": str(e)}


def _diag_cron(ctx):
    rc, out = ctx.run_cmd(["crontab", "-l"])
    matched = [l for l in out.splitlines() if "drainer" in l or "responder" in l]
    return {"rc": rc, "matched": matched}


def _diag_inflight(ctx):
    try:
        names = [f for f in os.listdir(ctx.here) if _INFLIGHT_RE.match(f)]
    except OSError as e:
        return {"error": str(e)}
    summ = []
    for f in names:
        try:
            with open(os.path.join(ctx.here, f)) as fh:
                st = json.load(fh)
            m = st.get("manifest", {})
            summ.append({"file": f, "batch_id": m.get("batch_id"),
                         "count": m.get("count"), "tasks": len(st.get("tasks", []))})
        except Exception as e:
            summ.append({"file": f, "error": str(e)})
    return {"inflight": summ}


def _diag_drain_dryrun(ctx):
    stats = ctx.relay.stats()
    hosts = ctx.discover_hosts(ctx.relay, ctx.server_id)
    plan = []
    for h in hosts:
        cq = ctx.code_q("code_queue", ctx.server_id, h)
        cc = ctx.code_q("code_ctrl", ctx.server_id, h)
        plan.append({"host": h or "<bare>",
                     "code_queue": cq, "code_queue_depth": stats.get(cq, 0),
                     "code_ctrl": cc, "code_ctrl_depth": stats.get(cc, 0)})
    return {"server_id": ctx.server_id or "<legacy>",
            "discovered_hosts": hosts, "plan": plan}


DIAGNOSTICS = {
    "config": _diag_config, "stats": _diag_stats, "gitrev": _diag_gitrev,
    "sandbox": _diag_sandbox, "proxy": _diag_proxy, "drainer-log": _diag_drainer_log,
    "cron": _diag_cron, "inflight": _diag_inflight, "drain-dryrun": _diag_drain_dryrun,
}


def run_diag(name, ctx):
    fn = DIAGNOSTICS.get(name)
    if fn is None:
        return {"ok": False, "error": "unknown diag: %s" % name}
    try:
        return {"ok": True, "output": fn(ctx)}
    except Exception as e:
        return {"ok": False, "error": str(e), "traceback": traceback.format_exc()[-800:]}


def handle_request(req, ctx):
    diag = req.get("diag", "")
    res = run_diag(diag, ctx)
    return {"req_id": req.get("req_id"), "server_id": ctx.server_id,
            "diag": diag, "ts": time.time(), **res}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add sandbox/npu-kernelgym/relay_debug_responder.py sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py
git commit -m "feat(npu): relay_debug_responder diagnostics + dispatch (9 whitelisted diags)"
```

---

### Task 4: CN responder — serve loop + env wiring + main

**Files:**
- Modify: `sandbox/npu-kernelgym/relay_debug_responder.py` (append `serve`, `make_ctx_from_env`, `main`)
- Test: `sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py` (extend)

**Interfaces:**
- Consumes: `npu_verify_worker.make_relay_from_env` (lazily, only in `make_ctx_from_env`).
- Produces:
  - `serve(relay, ctx, deadline: float, dequeue_wait: int = 5, now=time.time) -> int` (requests served).
  - `make_ctx_from_env() -> Ctx`
  - `main()`.

- [ ] **Step 1: Write the failing test**

Append to `test_relay_debug_responder.py`:

```python
class FakeRelayQ:
    """FIFO relay with enqueue+dequeue for the serve-loop test."""
    def __init__(self, queues=None):
        self.queues = {k: list(v) for k, v in (queues or {}).items()}
    def stats(self):
        return {k: len(v) for k, v in self.queues.items()}
    def health(self):
        return {"ok": True}
    def enqueue(self, q, item):
        self.queues.setdefault(q, []).append(item)
    def dequeue(self, q, wait=0):
        lst = self.queues.get(q) or []
        return lst.pop(0) if lst else None


def test_serve_one_cycle_routes_response():
    relay = FakeRelayQ({"debug_q:S1": [{"req_id": "R9", "diag": "config"}]})
    ctx = _ctx(relay=relay)
    ticks = iter([0, 0, 999])      # iter1 serves, iter2 empty, iter3 past deadline
    served = rdr.serve(relay, ctx, deadline=100, dequeue_wait=1,
                       now=lambda: next(ticks))
    assert served == 1
    resp = relay.queues["debug_resp:S1"][0]
    assert resp["req_id"] == "R9" and resp["server_id"] == "S1" and resp["ok"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py::test_serve_one_cycle_routes_response -v`
Expected: FAIL (`module 'relay_debug_responder' has no attribute 'serve'`).

- [ ] **Step 3: Implement `serve`, `make_ctx_from_env`, `main`**

Append to `sandbox/npu-kernelgym/relay_debug_responder.py`:

```python
def serve(relay, ctx, deadline, dequeue_wait=5, now=time.time):
    """Dequeue debug_q[:server], answer each request to debug_resp[:server], until
    deadline. Returns the number of requests served."""
    dq = _qname("debug_q", ctx.server_id)
    rq = _qname("debug_resp", ctx.server_id)
    served = 0
    while now() < deadline:
        req = relay.dequeue(dq, wait=dequeue_wait)
        if req is None:
            continue
        relay.enqueue(rq, handle_request(req, ctx))
        served += 1
    return served


def make_ctx_from_env():
    from npu_verify_worker import make_relay_from_env
    relay = make_relay_from_env()
    server_id = os.environ.get("RELAY_SERVER_ID", "")
    home = os.path.expanduser("~")
    return Ctx(
        relay=relay,
        server_id=server_id,
        repo=os.path.abspath(os.path.join(HERE, "..", "..")),
        here=HERE,
        sandbox_url=os.environ.get("NPU_SANDBOX_URL", "http://localhost:6999"),
        drainer_log=os.environ.get("DRAINER_LOG", os.path.join(home, "eason", "drainer.log")),
        token=os.environ.get("RELAY_TOKEN", ""),
        relay_url=os.environ.get("RELAY_URL", ""),
        relay_env_path=os.environ.get("RELAY_ENV_PATH", ""),
    )


def main():
    server_id = os.environ.get("RELAY_SERVER_ID", "")
    if server_id and not _SERVER_ID_RE.match(server_id):
        raise SystemExit("invalid RELAY_SERVER_ID %r: must match [A-Za-z0-9_-]{1,64}" % server_id)
    ttl = float(os.environ.get("DEBUG_RESPONDER_TTL", "1200"))
    ctx = make_ctx_from_env()
    deadline = time.time() + ttl
    print("[debug-responder] server=%s ttl=%gs listening on %s"
          % (server_id or "<legacy>", ttl, _qname("debug_q", server_id)), flush=True)
    served = serve(ctx.relay, ctx, deadline)
    print("[debug-responder] exit; served %d request(s)" % served, flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `$PY -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py -v`
Expected: PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add sandbox/npu-kernelgym/relay_debug_responder.py sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py
git commit -m "feat(npu): relay_debug_responder serve loop + env wiring + main"
```

---

### Task 5: CN wrapper — `run_debug_responder.sh`

**Files:**
- Create: `cluster/queue-relay/run_debug_responder.sh`
- Test: `cluster/queue-relay/tests/test_run_debug_responder.py`

**Interfaces:**
- Consumes: `.relay.env` (`RELAY_URL`/`RELAY_TOKEN`/`RELAY_SERVER_ID`), `npu_login_env.sh` (proxy).
- Produces: a launchable wrapper mirroring `run_npu_drainer.sh` (flock single-instance, env-sourced, TTL passthrough).

- [ ] **Step 1: Write the failing test**

Create `cluster/queue-relay/tests/test_run_debug_responder.py`:

```python
import os, subprocess

WRAP = os.path.join(os.path.dirname(__file__), "..", "run_debug_responder.sh")


def test_wrapper_exists_and_executable():
    assert os.path.isfile(WRAP)
    assert os.access(WRAP, os.X_OK)


def test_wrapper_parses_and_wires_responder():
    # bash -n: syntax check without executing
    subprocess.run(["bash", "-n", WRAP], check=True)
    text = open(WRAP).read()
    assert "relay_debug_responder.py" in text
    assert "flock" in text
    assert "DEBUG_RESPONDER_TTL" in text
    assert ".relay.env" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest cluster/queue-relay/tests/test_run_debug_responder.py -v`
Expected: FAIL (wrapper file does not exist).

- [ ] **Step 3: Implement the wrapper**

Create `cluster/queue-relay/run_debug_responder.sh`:

```bash
#!/usr/bin/env bash
# On-demand CN-side diagnostic responder for the relay debug channel. Bounded TTL,
# flock single-instance. Start it when debugging the batch link; it self-exits.
#
#   bash cluster/queue-relay/run_debug_responder.sh                       # 20-min session
#   DEBUG_RESPONDER_TTL=3600 bash cluster/queue-relay/run_debug_responder.sh
set -euo pipefail

RELAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$RELAY_DIR/../.." && pwd)"
SANDBOX_DIR="${SANDBOX_DIR:-$REPO/sandbox/npu-kernelgym}"
PY="${PY:-python3}"
LOCK="${DEBUG_RESPONDER_LOCK:-/tmp/relay_debug_responder.lock}"

NPU_LOGIN_ENV="${NPU_LOGIN_ENV:-$HOME/w84449419/npu_login_env.sh}"
[[ -f "$NPU_LOGIN_ENV" ]] && source "$NPU_LOGIN_ENV"   # sets https_proxy (best-effort)
[[ -n "${https_proxy:-}" ]] && export https_proxy
if [[ ! -f "$RELAY_DIR/.relay.env" ]]; then
  echo "[debug-responder] .relay.env not found at $RELAY_DIR/.relay.env" >&2; exit 2
fi
source "$RELAY_DIR/.relay.env"   # RELAY_URL + RELAY_TOKEN (+ RELAY_SERVER_ID)

if [[ -z "${RELAY_URL:-}" || -z "${RELAY_TOKEN:-}" ]]; then
  echo "[debug-responder] RELAY_URL/RELAY_TOKEN unset (source .relay.env)" >&2; exit 2
fi

export PYTHONPATH="$SANDBOX_DIR:$RELAY_DIR${PYTHONPATH:+:$PYTHONPATH}"
export RELAY_URL RELAY_TOKEN
export RELAY_SERVER_ID="${RELAY_SERVER_ID:-}"
export RELAY_ENV_PATH="$RELAY_DIR/.relay.env"
export DEBUG_RESPONDER_TTL="${DEBUG_RESPONDER_TTL:-1200}"

# -n: if a responder already holds the lock, exit immediately (single instance)
exec flock -n "$LOCK" "$PY" "$SANDBOX_DIR/relay_debug_responder.py"
```

- [ ] **Step 4: Make executable, run tests to verify they pass**

```bash
chmod +x cluster/queue-relay/run_debug_responder.sh
```
Run: `$PY -m pytest cluster/queue-relay/tests/test_run_debug_responder.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add cluster/queue-relay/run_debug_responder.sh cluster/queue-relay/tests/test_run_debug_responder.py
git commit -m "feat(relay): run_debug_responder.sh — on-demand CN responder wrapper"
```

---

### Task 6: Documentation

**Files:**
- Modify: `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md` (Chinese — partner: how to start the responder)
- Modify: `docs/round-batch-pipeline-usage.md` (operator: how to use `relay_debug.py`)

**Interfaces:** none (docs only).

- [ ] **Step 1: Add the partner section to `CHINA_SERVER_RUNBOOK.md`**

Append a new section `## 6. 诊断 responder(按需,给 GB10 远程排错用)`:

````markdown
## 6. 诊断 responder(按需,给 GB10 远程排错用)

当 GB10 侧要远程排查 batch 链路时,会请你**临时**起一个诊断 responder。它只读、白名单、
绑定时长后自动退出,不碰任务、不验证、不动队列里的批次。

```bash
cd /home/a00652497/bruce/rl4kernel/kernel_agent_distill
source "$HOME/w84449419/npu_login_env.sh"          # 代理(包装脚本也会 source,双保险)
bash cluster/queue-relay/run_debug_responder.sh     # 默认 20 分钟后自动退出
# 想跑久一点:
DEBUG_RESPONDER_TTL=3600 bash cluster/queue-relay/run_debug_responder.sh
```

- 它从 `cluster/queue-relay/.relay.env` 读 `RELAY_URL`/`RELAY_TOKEN`/`RELAY_SERVER_ID`
  (跟 drainer 同一份),所以 `RELAY_SERVER_ID` 要和你这台验证端一致。
- `flock` 保证同一时刻只有一个 responder;跑完会打印 `served N request(s)` 然后退出。
- 白名单诊断(只读):`config / stats / gitrev / sandbox / proxy / drainer-log / cron /
  inflight / drain-dryrun`。可在 `sandbox/npu-kernelgym/relay_debug_responder.py` 的
  `DIAGNOSTICS` 表里逐项审计。
````

- [ ] **Step 2: Add the operator section to `docs/round-batch-pipeline-usage.md`**

Add a new section `## 8c. Remote diagnostics over the relay (debug channel)`:

````markdown
## 8c. Remote diagnostics over the relay (debug channel)

When a batch "won't move" and you need to see what the CN side actually observes, use the
debug channel instead of hand-relaying copy-paste. Ask the CN partner to start the responder
(`bash cluster/queue-relay/run_debug_responder.sh`; §6 of CHINA_SERVER_RUNBOOK.md), then from
GB10:

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
cd /home/yubaifeng/e84381970/drkernel-lab
export RELAY_URL=https://47.76.103.20 RELAY_TOKEN=$(ssh vps 'sudo cat /opt/queue-relay/token.txt')

$PY cluster/queue-relay/relay_debug.py ping --server-id S1            # responder alive?
$PY cluster/queue-relay/relay_debug.py run stats --server-id S1       # CN's /stats view
$PY cluster/queue-relay/relay_debug.py run drain-dryrun --server-id S1 # what CN would drain
$PY cluster/queue-relay/relay_debug.py run gitrev --server-id S1      # is CN on current code?
```

Diags: `config, stats, gitrev, sandbox, proxy, drainer-log, cron, inflight, drain-dryrun`.
`run` blocks up to `--wait` seconds (default 120) for the matching response; if it times out,
the responder probably isn't running. The most common batch-stall finding: GB10's `stats`
shows `code_ctrl:S1:hX=1` but CN's `run stats` shows 0 (different relay/token), or CN's
`drain-dryrun` discovers no hosts (server_id/host_id mismatch), or `gitrev` shows CN behind the
namespacing commits. The relay must have been redeployed once (`deploy.sh`) so `debug_q`/
`debug_resp` are whitelisted.
````

- [ ] **Step 3: Commit**

```bash
git add cluster/queue-relay/CHINA_SERVER_RUNBOOK.md docs/round-batch-pipeline-usage.md
git commit -m "docs: relay debug-channel usage (CN partner + GB10 operator)"
```

---

## Final verification

- [ ] **Run the full new+touched test set**

Run:
```bash
$PY -m pytest \
  cluster/queue-relay/tests/test_shim_namespaced_queues.py \
  cluster/queue-relay/tests/test_shim_control_queues.py \
  cluster/queue-relay/tests/test_relay_debug.py \
  cluster/queue-relay/tests/test_run_debug_responder.py \
  sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py -v
```
Expected: all PASS.

- [ ] **Confirm no stray edits to other working-tree files** (`git status` shows only the files in this plan's manifest as new commits).
```
