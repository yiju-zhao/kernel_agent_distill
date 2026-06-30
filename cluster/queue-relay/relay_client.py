#!/usr/bin/env python3
"""Tiny client for the cross-site HTTPS queue relay (stdlib only).

Works on both ends:
  - GB10 (generator): no proxy, RELAY_URL can be https://47.76.103.20
  - China server (verifier): MUST go through the corporate proxy and use a
    HOSTNAME (bare IP is blocked by the gateway), e.g. https://47.76.103.20.nip.io
    with https_proxy set (source cluster/queue-relay/.relay.env first, or the drainer wrapper does it for you).

Library:
    from relay_client import Relay
    r = Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
              proxy=os.environ.get("https_proxy"))
    r.enqueue("code_queue", {"task_id": 1, "code": "..."})
    item = r.dequeue("code_queue", wait=25) # -> dict or None

CLI:
    RELAY_TOKEN=... python relay_client.py health
    RELAY_TOKEN=... python relay_client.py stats
    RELAY_TOKEN=... python relay_client.py enqueue code_queue '{"task_id":1}'
    RELAY_TOKEN=... python relay_client.py dequeue code_queue [wait_seconds]
    RELAY_TOKEN=... python relay_client.py stream-dequeue [code_queue]
"""
import os, sys, json, ssl, urllib.request


class Relay:
    def __init__(self, url, token, proxy=None, verify=False, timeout=30):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout
        handlers = []
        if proxy:
            handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        ctx = ssl.create_default_context()
        if not verify:  # gateway MITM re-signs anyway; app-level token is the real auth
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
        self._op = urllib.request.build_opener(*handlers)

    def _req(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Authorization", "Bearer " + self.token)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with self._op.open(req, timeout=self.timeout) as r:
            return json.loads(r.read() or b"{}")

    def health(self):            return self._req("GET", "/health")
    def stats(self):             return self._req("GET", "/stats")
    def enqueue(self, q, item):  return self._req("POST", "/enqueue", {"queue": q, "item": item})
    def dequeue(self, q, wait=0):
        body = {"queue": q}
        if wait:
            body["wait"] = wait
        old_timeout = self.timeout
        if wait and self.timeout <= wait:
            self.timeout = wait + 10
        try:
            return self._req("POST", "/dequeue", body).get("item")
        finally:
            self.timeout = old_timeout

    def stream_dequeue(self, q):
        req = urllib.request.Request(
            self.url + "/stream_dequeue",
            data=json.dumps({"queue": q}).encode(),
            method="POST",
        )
        req.add_header("Authorization", "Bearer " + self.token)
        req.add_header("Content-Type", "application/json")
        with self._op.open(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.strip()
                if not line:
                    continue
                yield json.loads(line)


def _cli():
    url = os.environ.get("RELAY_URL", "https://47.76.103.20.nip.io")
    token = os.environ.get("RELAY_TOKEN", "")
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    r = Relay(url, token, proxy=proxy)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "health"
    if cmd == "health":
        print(json.dumps(r.health()))
    elif cmd == "stats":
        print(json.dumps(r.stats()))
    elif cmd == "enqueue":
        print(json.dumps(r.enqueue(sys.argv[2], json.loads(sys.argv[3]))))
    elif cmd == "dequeue":
        wait = float(sys.argv[3]) if len(sys.argv) > 3 else 0
        print(json.dumps(r.dequeue(sys.argv[2], wait=wait)))
    elif cmd == "stream-dequeue":
        q = sys.argv[2] if len(sys.argv) > 2 else "code_queue"
        for event in r.stream_dequeue(q):
            print(json.dumps(event), flush=True)
    else:
        print("usage: relay_client.py {health|stats|enqueue Q JSON|dequeue Q [WAIT]|stream-dequeue [Q]}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    _cli()
