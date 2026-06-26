# Relay diagnostic-command channel — design spec

**Date:** 2026-06-26
**Branch context:** `multi-server-relay-routing`
**Status:** approved for planning

## 1. Motivation

The cross-site batch pipeline (GB10 generator → relay VPS → CN NPU verifier) moved from a
long-lived polling worker (`verify_loop.py`) to a cron `drain-once-and-exit` drainer
(`npu_batch_drainer.py`). With polling there was always a live CN process to observe; in batch
mode the CN side is **offline between cron ticks**, so when a batch "doesn't move" there is no
live endpoint to ask "what do you see?". Today the operator debugs this by hand-relaying
copy-pasted output from the CN partner.

This spec defines a **diagnostic-command channel over the existing relay** so the GB10 side
(driven by Claude via Bash) can pull a fixed, whitelisted set of diagnostics from a specific CN
verifier and debug the batch link without manual copy-paste.

### Constraints that shape the design

- The CN server sits behind a TLS-decrypting corporate gateway. It can **only connect outward**
  to the relay (bare IP blocked; hostname-over-proxy only). GB10 cannot reach CN directly.
  Therefore "get info from CN" must be: CN pushes into a relay queue, GB10 dequeues it.
- The relay (`shim.py`) is a dumb token-authed SQLite FIFO. It does not execute anything.
- The CN repo is checked out at `/home/a00652497/bruce/rl4kernel/kernel_agent_distill`
  (user `a00652497`). The drainer/responder live under its `sandbox/npu-kernelgym/`; wrapper
  scripts derive `REPO` from their own location, so no path is hardcoded.

## 2. Decisions (locked during brainstorming)

| # | Decision | Rationale |
|---|---|---|
| D1 | **Fixed diagnostic whitelist**, not arbitrary command RPC | Bounded blast radius on a corporate NPU box; partner can audit the exact command set. |
| D2 | **On-demand short-lived responder** the CN partner starts when we debug | Near-real-time (seconds), and **independent of the drainer** — so it can diagnose a broken drainer. |
| D3 | Include an active **`drain-dryrun`** diagnostic alongside read-only ones | Directly reproduces "batch doesn't move" by exercising discovery/routing **without** verifying or consuming tasks. |
| D4 | Responder is **debug-only** (no polling/verify logic) | YAGNI — it is a diagnostic tool, not a second verifier. |
| D5 | Responder TTL default **20 min** (`DEBUG_RESPONDER_TTL` override) | Long enough for a session, short enough to self-terminate. |

## 3. Architecture

Four components, reusing the existing GB10/relay/CN split.

```
GB10 (debugger)                  Relay VPS :443                 CN verifier (on-demand)
  relay_debug.py run <diag> ──HTTPS(direct)──► queue-relay ◄──HTTPS(proxy+hostname)── relay_debug_responder.py
    └ enqueue debug_q[:S]            (SQLite FIFO)                   └ dequeue debug_q[:S]
    └ poll   debug_resp[:S]                                         └ run whitelisted diag
                                                                    └ enqueue debug_resp[:S]
```

### 3.1 Relay — `cluster/queue-relay/shim.py` (modify)

Add two queues to the whitelist so the channel exists:

- `ALLOWED_QUEUES` gains `debug_q`, `debug_resp`.
- `_QUEUE_RE` gains `debug_q|debug_resp` as accepted bases, so `debug_q:{server_id}` (one
  namespacing segment) is accepted exactly like the batch queues.

This is the only relay change. `live_queue_stats()` will additionally surface `debug_q:0` /
`debug_resp:0`; harmless — the drainer's `discover_pending_hosts` only matches `code_ctrl*` and
ignores them. **Requires one relay redeploy** (`bash cluster/queue-relay/deploy.sh`) — the
operator already redeploys for batch mode.

### 3.2 GB10 tool — `cluster/queue-relay/relay_debug.py` (new, stdlib)

A CLI mirroring `relay_client.py`; imports `Relay` from `relay_client`. Reads `RELAY_URL`,
`RELAY_TOKEN`, `https_proxy` from env (no proxy on GB10). Claude drives it via Bash.

Queue naming helper: `_qname(base, server_id) -> base if not server_id else f"{base}:{server_id}"`.

Subcommands:

- `run <diag> [--server-id S] [--wait N=120]` — the primary call. Generate
  `req_id = secrets.token_hex(8)`; enqueue `{req_id, diag, ts}` to `debug_q[:S]`; then poll
  `debug_resp[:S]` until a response whose `req_id` matches arrives or `N` seconds elapse. Prints
  the matched response (pretty JSON) and exits 0; on timeout prints
  `no response in Ns — is the CN responder running?` and exits 1.
- `request <diag> [--server-id S]` — enqueue only; print the `req_id`.
- `poll [--server-id S] [--wait N=25]` — dequeue and print the next response (or `null`).
- `ping [--server-id S]` — `run config` with a short wait; reports responder alive / not.

**Stale-response rule:** responses whose `req_id` doesn't match are skipped (consumed and
discarded). This assumes **one debugger at a time per `server_id`** — acceptable for our use; a
concurrent second debugger on the same server could race (noted as a limitation, §8).

### 3.3 CN responder — `sandbox/npu-kernelgym/relay_debug_responder.py` (new)

Lives beside the drainer so it can import its read-only helpers. `HERE = dirname(__file__)`,
`REPO` two levels up. Reuses `make_relay_from_env()` from `npu_verify_worker` and
`discover_pending_hosts` from `npu_batch_drainer`. Reads `RELAY_SERVER_ID` (its own identity).

**Loop (bounded):** until `deadline = now + TTL`, `req = relay.dequeue(debug_q[:server], wait=5)`;
if `None`, continue; else dispatch `req["diag"]` through the hardcoded `DIAGNOSTICS` table,
build `{req_id, server_id, diag, ok, output|error, ts}`, enqueue to `debug_resp[:server]`. On
exit, print a one-line summary (requests served).

**Dispatch contract (`run_diag(name, ctx) -> dict`):** each diagnostic is a fixed function with
**no wire arguments reaching a shell** — `req["diag"]` only selects a function; nothing from the
request is interpolated into a command. Unknown `name` → `{ok: false, error: "unknown diag"}`.
Any exception → `{ok: false, error: <msg>, traceback: <tail>}`. Structured so `run_diag` and the
serve loop are unit-testable with a fake relay/ctx (subprocess + HTTP calls injectable).

### 3.4 CN wrapper — `cluster/queue-relay/run_debug_responder.sh` (new)

Mirrors `run_npu_drainer.sh`: derive `RELAY_DIR`/`REPO`/`SANDBOX_DIR`; source
`$HOME/w84449419/npu_login_env.sh` (proxy) and `$RELAY_DIR/.relay.env`
(`RELAY_URL`/`RELAY_TOKEN`/`RELAY_SERVER_ID`); export `PYTHONPATH=$SANDBOX_DIR:$RELAY_DIR`;
`flock -n /tmp/relay_debug_responder.lock` (single instance; second start exits immediately);
`exec "$PY" "$SANDBOX_DIR/relay_debug_responder.py"`. Honors `DEBUG_RESPONDER_TTL`. The partner
starts it on demand:

```bash
bash cluster/queue-relay/run_debug_responder.sh            # 20-min session
DEBUG_RESPONDER_TTL=3600 bash cluster/queue-relay/run_debug_responder.sh   # 1-hour session
```

## 4. Diagnostic whitelist

All read-only and fixed-argv except `drain-dryrun`, which exercises **discovery/routing only**
(no dequeue, no verify, no task consumption).

| diag | Answers | Implementation (read-only) |
|---|---|---|
| `config` | CN's effective config | `RELAY_URL`, `RELAY_SERVER_ID`, token `sha256[:12]` fingerprint (never plaintext), `.relay.env` path, `NPU_SANDBOX_URL`, python version, hostname, `HERE`/`REPO`. |
| `stats` | What CN sees from `GET /stats` **via its own proxy+token** | `relay.stats()`. The key cross-check vs GB10's view — catches different-relay/token and queue-name mismatches. |
| `gitrev` | Is CN on the namespacing code? | `git -C $REPO rev-parse --short HEAD`, branch, last-commit date, dirty-file count. |
| `sandbox` | Is the NPU sandbox up? | HTTP `GET {NPU_SANDBOX_URL}/health`, short timeout. **Default may be `:6999`, not `:10907`** — use `NPU_SANDBOX_URL`. |
| `proxy` | Is the corp proxy session alive? | `https_proxy` set/unset (host:port only) + `relay.health()` probe through it. |
| `drainer-log` | Recent drainer output | Last ~40 lines of `DRAINER_LOG` (default `$HOME/eason/drainer.log`), read in Python (no shell). |
| `cron` | Is the drainer scheduled? | `crontab -l` (fixed argv), filter lines mentioning `drainer`/`responder` in Python. |
| `inflight` | Is a batch stuck mid-drain? | List `.npu_drainer_inflight.*.json` under the sandbox dir; summarize each (`batch_id`, `count`, `len(task_ids)`). |
| `drain-dryrun` | Why won't the batch move? | `relay.stats()` + `discover_pending_hosts(relay, server_id)`; for each discovered host show computed `code_queue`/`code_ctrl` names and their depths. **No dequeue, no verify.** |

## 5. Data shapes

- **Request** (`debug_q[:server]`): `{"req_id": "<hex>", "diag": "<name>", "ts": <float>}`.
- **Response** (`debug_resp[:server]`):
  `{"req_id": "<hex>", "server_id": "<S|''>", "diag": "<name>", "ok": <bool>, "output": <any>, "error": <str?>, "ts": <float>}`.

## 6. Security

- Whitelist hardcoded in the responder; `req["diag"]` selects a function only.
- **No wire data reaches a shell** — every subprocess call is fixed argv (`git -C $REPO …`,
  `crontab -l`); no `shell=True`, no interpolation of request fields.
- Token never echoed — `config` returns a `sha256[:12]` fingerprint only.
- Responder is bounded (TTL) and single-instance (`flock -n`); partner starts it deliberately.
- Partner can audit the whole `DIAGNOSTICS` table in one file before running it.

## 7. Error handling

| Situation | Behavior |
|---|---|
| No responder running | GB10 `run` times out → `no response in Ns — is the CN responder running?` (exit 1). |
| Diag raises | Responder catches → `{ok: false, error, traceback: <tail>}`; loop continues. |
| Stale response (old `req_id`) | GB10 skips it and keeps polling until deadline. |
| Unknown diag | `{ok: false, error: "unknown diag"}`. |
| Bad `RELAY_SERVER_ID` | Responder exits with the same regex validation message the drainer uses. |

## 8. Out of scope / known limitations

- **Arbitrary command RPC** — rejected (D1).
- **Auto-starting the CN responder from GB10** — impossible by construction (CN only connects
  out); the partner starts it.
- **Multiple concurrent debuggers on one `server_id`** — responses are matched by `req_id` but a
  competing debugger can consume another's response. Use one debugger per server at a time.
- **Legacy polling compatibility** in the responder — excluded (D4).

## 9. Testing (TDD)

| Target | Test | Asserts |
|---|---|---|
| shim queues | `tests/test_shim_namespaced_queues.py` (extend) | `is_allowed_queue` accepts `debug_q`, `debug_resp`, `debug_q:S1`, `debug_resp:S1`; rejects a malformed name. |
| responder dispatch | `…/tests/test_relay_debug_responder.py` (new) | known diag → `ok:true` + shape; unknown → `ok:false`; raising diag → `ok:false`+error; subprocess/HTTP injectable. |
| responder loop | same | one serve cycle over an in-memory fake relay: request in → response enqueued to `debug_resp[:server]` with matching `req_id`+`server_id`; loop exits at deadline. |
| GB10 CLI | `cluster/queue-relay/tests/test_relay_debug.py` (new) | `run` enqueues request then matches response by `req_id`; stale `req_id` skipped; timeout → exit 1 + message; clock/relay injectable. |

Reuse the existing fake-relay patterns from `test_run_npu_drainer.py` / `test_shim_server.py`.

## 10. Cross-component dependencies

- **Relay redeploy required** (new `debug_q`/`debug_resp` queues) — folded into the batch-mode
  redeploy the operator already does.
- **No change to `npu_batch_drainer.py`** — `drain-dryrun` reuses `discover_pending_hosts`
  read-only.
- **CN partner must `git pull`** to get `relay_debug_responder.py` + `run_debug_responder.sh`,
  and start the responder when we debug.

## 11. File manifest

| Action | Path |
|---|---|
| modify | `cluster/queue-relay/shim.py` (2 queues) |
| add | `cluster/queue-relay/relay_debug.py` (GB10 CLI) |
| add | `sandbox/npu-kernelgym/relay_debug_responder.py` (CN responder) |
| add | `cluster/queue-relay/run_debug_responder.sh` (CN wrapper) |
| add | `cluster/queue-relay/tests/test_relay_debug.py` |
| add | `sandbox/npu-kernelgym/npu_verify/tests/test_relay_debug_responder.py` |
| modify | `cluster/queue-relay/tests/test_shim_namespaced_queues.py` (debug-queue asserts) |
| modify | `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md` (Chinese: how the partner starts the responder) |
| modify | `docs/round-batch-pipeline-usage.md` (operator: how to use `relay_debug.py`) |
