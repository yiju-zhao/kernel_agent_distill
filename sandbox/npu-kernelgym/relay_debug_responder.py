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


def serve(relay, ctx, deadline, dequeue_wait=5, now=time.time, sleep=time.sleep):
    """Dequeue debug_q[:server], answer each request to debug_resp[:server], until
    deadline. Returns the number of requests served. A transient relay error (proxy
    blip, 5xx, timeout) is logged and skipped — the responder keeps serving until its
    TTL rather than dying on the flaky link it exists to debug."""
    dq = _qname("debug_q", ctx.server_id)
    rq = _qname("debug_resp", ctx.server_id)
    served = 0
    while now() < deadline:
        try:
            req = relay.dequeue(dq, wait=dequeue_wait)
            if req is None:
                continue
            relay.enqueue(rq, handle_request(req, ctx))
            served += 1
        except Exception as e:
            print("[debug-responder] transient relay error: %s" % e, flush=True)
            sleep(dequeue_wait)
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
