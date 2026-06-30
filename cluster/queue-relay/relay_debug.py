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
    Responses with a different req_id (stale, from another session) are dropped.
    The deadline is checked only between long-polls, so the actual wait can overshoot
    by up to `dequeue_wait` seconds."""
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
