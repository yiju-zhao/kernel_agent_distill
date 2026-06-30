# Distributed inference ↔ verification: cross-site link

**GB10 (inference) ↔ relay VPS (HK) ↔ China server (verification, Huawei green zone)**

GB10 generates kernel code; the China server (inside a Huawei corporate "green zone")
runs verification; feedback flows back. Neither end accepts inbound connections, so a
public relay VPS in Hong Kong is the rendezvous — both sides connect **out** to it.

> **Status (2026-06-07): SOLVED and in use.** The transport is a small **HTTPS queue
> relay** on the VPS. The earlier **frp + Redis-tunnel** design (previous version of this
> doc) does **not** work behind the Huawei gateway — see *Why this design* below before
> reaching for frp again. Code lives in `cluster/queue-relay/`.

---

## 1. Current architecture — HTTPS queue relay

```
GB10 (generator)                    Relay VPS  47.76.103.20            China server (verifier)
  relay_client.py ──HTTPS(direct, bare IP)──►  queue-relay :443  ◄──HTTPS(via corp proxy, ──  relay_client.py
                                               (SQLite FIFO,           hostname 47.76.103.20.nip.io)
                                                token auth)

  code_queue   : GB10 enqueue  → China dequeue       (tasks)
  result_queue : China enqueue → GB10 dequeue        (verdicts)
```

- **One public service**: a stdlib-only Python HTTPS server on the VPS, `:443`, backed by
  SQLite (durable across restarts). It is the *only* port the cross-site path needs.
- **Why HTTPS request/response and not a tunnel**: the China egress gateway only passes
  ordinary HTTPS to a hostname. Everything else (frp, raw tunnels, even HTTPS to a bare
  IP) is blocked or reset. See §3.

### Endpoints (JSON; header `Authorization: Bearer <TOKEN>`)

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | — (no auth) | `{"ok": true}` |
| GET | `/stats` | — | `{"code_queue": n, "result_queue": m}` |
| POST | `/enqueue` | `{"queue","item"}` | `{"ok": true, "id": <int>}` |
| POST | `/dequeue` | `{"queue"}` | `{"item": <obj>|null}` |

Queue names are whitelisted to `code_queue`, `result_queue`. `dequeue` is **non-blocking**
(returns `{"item": null}` when empty) — clients poll.

### Per-side connection settings

| | Endpoint (`RELAY_URL`) | Proxy | Notes |
|---|---|---|---|
| **GB10** (generator) | `https://47.76.103.20` | none | direct, bare IP is fine (no gateway on GB10's side) |
| **China** (verifier) | `https://47.76.103.20.nip.io` | **must** set `https_proxy` | configured in `cluster/queue-relay/.relay.env` (`http_proxy`/`https_proxy` lines); **hostname required** (bare IP is blocked) |

`nip.io` is free wildcard DNS: `47.76.103.20.nip.io` resolves to `47.76.103.20`. It exists
only to give the gateway a *hostname* to allow — no domain registration needed. `sslip.io`
works as a fallback.

### Files (`drkernel-lab/cluster/queue-relay/`)

| File | Role |
|---|---|
| `shim.py` | the VPS service (stdlib `http.server` + `ssl` + `sqlite3`) |
| `deploy.sh` | one-shot deploy from GB10: scp + install under `/opt/queue-relay/` + systemd |
| `relay_client.py` | tiny client for both ends (`Relay.enqueue/dequeue/stats/health`) |

---

## 2. Queue protocol & client usage

| Key | Direction | JSON shape |
|---|---|---|
| `code_queue` | GB10 → China | `{task_id, code, metadata}` |
| `result_queue` | China → GB10 | `{task_id, passed, feedback, metrics}` |

**GB10 (generator)** — submit a task, poll for its result:
```python
import os, time, uuid
from relay_client import Relay
r = Relay("https://47.76.103.20", os.environ["RELAY_TOKEN"])   # direct, no proxy

def submit(code, metadata):
    tid = str(uuid.uuid4())
    r.enqueue("code_queue", {"task_id": tid, "code": code, "metadata": metadata})
    return tid

def wait_for_result(task_id, timeout=600, poll=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = r.dequeue("result_queue")
        if res is None:
            time.sleep(poll); continue
        if res.get("task_id") == task_id:
            return res
        r.enqueue("result_queue", res)        # not ours (only if >1 in flight) — requeue
        time.sleep(poll)
    raise TimeoutError(task_id)
```

**China server (verifier)** — pop tasks, run, push verdicts:
```python
import os, time
from relay_client import Relay
# prerequisite: source cluster/queue-relay/.relay.env   (sets https_proxy)
r = Relay("https://47.76.103.20.nip.io", os.environ["RELAY_TOKEN"],
          proxy=os.environ["https_proxy"])

while True:
    task = r.dequeue("code_queue")
    if task is None:
        time.sleep(2); continue
    fb = run_verification(task["code"], task.get("metadata", {}))   # KernelGYM / NCU etc.
    r.enqueue("result_queue", {"task_id": task["task_id"],
                               "passed": fb["passed"], "feedback": fb,
                               "metrics": fb.get("metrics", {})})
```

`relay_client.py` is in `cluster/queue-relay/` on GB10; on the China server paste a copy to
`~/relay_client.py` (it is stdlib-only — runs on `/home/anaconda3/bin/python3`).

Quick curl smoke test (China side):
```bash
source cluster/queue-relay/.relay.env   # sets https_proxy + RELAY_URL + RELAY_TOKEN
curl -sk --proxy "$https_proxy" -H "Authorization: Bearer $RELAY_TOKEN" -H 'Content-Type: application/json' \
  -d '{"queue":"code_queue"}' "$RELAY_URL/dequeue"
```

### Round-based batch mode (recommended when the CN link is flaky)

Instead of a long-lived CN daemon, GB10 generates a whole **round** of kernels
locally (one per still-open problem), commits them as ONE batch
(`code_queue` items + a `code_ctrl` manifest written last), and polls for the
result manifest. CN runs the drainer (`npu_drainer.sh`) in a detached poll loop: each
tick does one `GET /stats`, and if `code_ctrl>0` it drains the whole batch, verifies all,
pushes results + `result_ctrl` (last), and exits. The CN connection only lives for one drain
(minutes), not the whole job. Alignment is tracked in a GB10 SQLite DB
(`track.db`); see `docs/superpowers/specs/2026-06-22-relay-batch-bsp-pipeline-design.md`.

GB10:  `RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<tok> bash distill/geak/run_round_batch.sh problems/<set>.jsonl results/<name> <limit>`
CN:    `bash cluster/queue-relay/npu_drainer.sh start 60`  (background drain loop, no crontab; also `once`/`stop`/`status`/`monitor`)

**Multi-generator:** queues are namespaced per generator as `{base}:{host_id}` when
`RELAY_HOST_ID` is set; the relay accepts them by pattern and `/stats` reports live queues,
so the CN drainer discovers and serves all active hosts. See
`docs/superpowers/specs/2026-06-23-multi-host-relay-fanin-design.md`.

> **Multi-server (2026-06-25):** the code-side queues carry an optional `server_id` segment
> (`code_queue:{server_id}:{host_id}`) so multiple CN verifiers can share one relay; each
> drainer scopes to `code_ctrl:{its server_id}:*` and results still route home by `host_id`.
> See `docs/superpowers/specs/2026-06-25-multi-server-relay-routing-design.md`.

---

## 3. Why this design — the Huawei green-zone gateway (hard-won)

The China server's only egress is a Huawei corporate gateway
(`80.253.16.50:6688`, requires auth; internet egress seen by the VPS as `98.158.95.114`).
It is a **TLS-decrypting (MITM) + URL/destination-filtering appliance** —
`Server: netentsec`, and it presents certs issued by
`C=CN, O=Huawei, CN=Huawei Web Secure Internet Gateway CA V2` (it terminates TLS, inspects,
re-signs). This defeats tunnels at every layer. Observed **live, against a confirmed-healthy
frps**:

| What we sent through the gateway | Result | What it proves |
|---|---|---|
| frp `stcp` + `transport.tls` | login **reaches** frps (it decrypts & logs it), then conn dies ~0.2 s later → client `connect to server error: EOF` | gateway lets the TLS handshake + first exchange through, then **resets the non-HTTP frp stream** |
| frp `transport.protocol=websocket` | `connect to server error: bad status` | gateway sees frp's **cleartext** WS upgrade inside the tunnel and **refuses it at the HTTP layer** (frps itself returns `101` — verified from GB10) |
| plain HTTPS to **bare IP** `https://47.76.103.20` | `HTTP/1.1 302` → `…/proxycontrolwarn/httpwarning…?ori_url=<base64 of https://47.76.103.20>` | gateway **blocks access-by-IP** outright (redirect to a "policy warning" page) |
| plain HTTPS to a **hostname** `https://47.76.103.20.nip.io` (and `…sslip.io`) | **200 OK**, request reaches our VPS | gateway **allows ordinary HTTPS to a hostname** (github.com / baidu.com were always allowed too) |

**Net:** behind this gateway, the *only* thing that works is **ordinary HTTPS
request/response to a hostname**. So the transport is exactly that — a token-auth HTTPS
queue. frp and all raw/persistent tunnels are dead ends here; do not retry them.

The MITM also means **server-cert verification is pointless** on the China side (the client
only ever sees the gateway's re-signed cert) — so `relay_client.py` uses `verify=False` and
the **bearer token is the real authentication**.

### Diagnostic gotchas (so the next person doesn't lose hours)

- **Confirm frps health before blaming the client.** Early `EOF`s coincided with frps
  crash-looping on the VPS (`bind: address already in use` — a duplicate instance held
  `:7000`). A dead/duplicate server gives the *same* `EOF` as a gateway reset. Always
  `systemctl restart frps` (never hand-launch a second `frps`) and check
  `journalctl -u frps`.
- **Clock skew lies.** The China server's clock ran minutes off the VPS; that made a
  background frpc's "login then exit" loop *look* time-aligned with the foreground client's
  failures. **Correlate by frp run-id, not wall-clock.**
- **Boundary evidence is decisive.** The single most useful check was the VPS frps log:
  *did the login reach frps?* "Yes, then reset" ⇒ gateway kills established streams; "never
  arrived" ⇒ blocked earlier. That split the whole problem.
- A stray China-side frpc reconnecting every ~12 s spammed the frps log from
  `98.158.95.114` — kill leftover frpc (`pkill -x frpc`) when done testing.

---

## 4. Infrastructure reference

**GB10 (hub / generator)** — aarch64, behind NAT on every interface (WiFi CGNAT, private
LAN `192.168.1.101`, Tailscale) ⇒ no inbound. Reaches the VPS directly outbound. Local
Redis `127.0.0.1:6379` is used for *its own* eval store (KernelGYM), **not** for the
cross-site queue anymore.

**Relay VPS** — Alibaba Cloud Hong Kong, public IP `47.76.103.20`, Ubuntu 22.04 x86_64
(~¥24/mo). Security group: only **22** (SSH) and **443** (relay) are needed now; **7000**
and **6379** (old frp/redis) can be closed. SSH alias `vps` in `~/.ssh/config` on GB10
(key `~/.ssh/id_ed25519_vps`); sudo is passwordless there.

**China server (verifier)** — Huawei green zone, user `f00518697`, aarch64. Python at
`/home/anaconda3/bin/python3` (stdlib only — no extra pip needed for `relay_client.py`).
Corporate proxy is configured in `cluster/queue-relay/.relay.env` (`http_proxy`/`https_proxy`/
`ALL_PROXY` lines set to `http://f00518697:<password>@80.253.16.50:6688`).
`no_proxy` includes `127.0.0.1,localhost`.

**Secrets** (never inline in this doc):
- Relay bearer token → `/opt/queue-relay/token.txt` on the VPS (root, 0600). Read with
  `ssh vps 'sudo cat /opt/queue-relay/token.txt'`. Set it as `RELAY_TOKEN` on both ends.
- Corporate proxy password → inside `cluster/queue-relay/.relay.env` on the China server (the `http_proxy`/`https_proxy` lines).
- (Obsolete) the old frp `secretKey` / Redis password live in `run/stcp_secret.txt` /
  `run/redis_password.txt` on GB10 — only relevant if the retired frp path is ever revived.

---

## 5. Operations

**Deploy / update the relay** (from GB10):
```bash
bash drkernel-lab/cluster/queue-relay/deploy.sh
# scp shim.py -> VPS, install under /opt/queue-relay/, gen cert+token, systemd `queue-relay`,
# then prints is-active / health / TOKEN.
```

**Verify** (VPS-local, or via `ssh vps`):
```bash
systemctl is-active queue-relay            # active
curl -ks https://127.0.0.1/health          # {"ok": true}
# queue depths from anywhere with the token:
RELAY_TOKEN=$(ssh vps 'sudo cat /opt/queue-relay/token.txt')
curl -ks -H "Authorization: Bearer $RELAY_TOKEN" https://47.76.103.20/stats
```

**Rotate the token:**
```bash
ssh vps 'sudo bash -c "umask 077; openssl rand -hex 32 > /opt/queue-relay/token.txt"; sudo systemctl restart queue-relay'
# then update RELAY_TOKEN on GB10 and the China server.
```

**Retire the obsolete frp path** (optional cleanup):
```bash
sudo systemctl disable --now frpc          # GB10  (done 2026-06-07)
ssh vps 'sudo systemctl disable --now frps'
# Alibaba console: remove inbound security-group rules 7000 and 6379 (KEEP 22 and 443).
# China server: pkill -x frpc   (stop the stray ~12s reconnect loop)
```

---

## 6. Obsolete — do NOT use (kept only as a signpost)

The previous version of this doc described a **frp + Redis-tunnel** main approach (expose
GB10's Redis via frp; China runs `frpc` with `transport.proxyURL` and talks `redis-cli`),
plus an "HTTP API over frp" alternate. **Both are dead behind the Huawei gateway** (§3):
frp-over-TLS is reset after login, frp-websocket is refused, and even plain HTTPS to the
bare VPS IP is policy-blocked. The HTTPS queue relay (§1) replaced all of it. If you need
the old steps for archaeology, they are in this file's git history.
