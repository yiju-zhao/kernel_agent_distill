# Multi-server relay routing (`server_id` addressing)

**Date:** 2026-06-25
**Status:** Design approved, pending spec review → implementation plan
**Builds on:** the multi-host relay fan-in
(`docs/superpowers/specs/2026-06-23-multi-host-relay-fanin-design.md`), which is itself an
extension of the round-based batch (BSP) pipeline
(`docs/superpowers/specs/2026-06-22-relay-batch-bsp-pipeline-design.md`). This is an additive
extension; single-server behavior is preserved unchanged.

---

## 1. Problem

The pipeline today is **N generator hosts → 1 relay → 1 CN verifier**. The relay queues are
namespaced by `host_id`, so many GB10 generators can share one relay and one CN drainer; the
drainer's `drain_all` discovers **every** pending host from `/stats` and verifies all of them.

We want **multiple independent CN verifier servers** to share the same relay VPS as common
infrastructure (e.g. different projects pooling one relay) **without stepping on each other**.
The blocker: a second CN drainer running `drain_all` against the shared relay would dequeue
**another server's** batches and push verdicts from the wrong NPU sandbox back to the
originating host — cross-tenant contamination.

**Goal:** a host *addresses* each batch to a specific verifier; a verifier serves many hosts;
verdicts return to the originating host; adding a server or a host needs no relay redeploy;
single-server deployments are untouched. The routing — not a separate "project" concept — is
the isolation boundary.

## 2. Routing model (locked during brainstorming)

A **`batch_id`** is produced by one **`host_id`** (a generator) and contains many `task_id`s.
The host **addresses** the batch to one **`server_id`** (a CN verifier). A `server_id` receives
many batches from many hosts, verifies them, and returns each batch's verdicts **to its
originating `host_id`**. Routing keys split by direction:

- **Code side (host → server):** keyed by **`server_id`** (the destination verifier), with
  `host_id` as a sub-namespace so concurrent hosts targeting one server stay batch-isolated.
- **Result side (server → host):** keyed by **`host_id`** (the destination generator) —
  exactly as today. The host neither knows nor cares which server replied.

Decisions:

1. **Two-level code namespace, host-keyed results (locked grammar).**
   `code_queue:{server_id}:{host_id}` / `code_ctrl:{server_id}:{host_id}` on the code side;
   `result_queue:{host_id}` / `result_ctrl:{host_id}` on the result side. Keying the code
   queue by `server_id` *alone* was rejected: two hosts targeting one server would interleave
   in one FIFO `code_queue:{server}`, breaking the "manifest says count=N, dequeue exactly N"
   batch barrier. The `host_id` sub-segment preserves it; the server still discovers all its
   inbound work via `code_ctrl:{server_id}:*`.
2. **No project/tenant concept.** Different `server_id`s never collide on the code side;
   different `host_id`s never collide on the result side. The addressing *is* the boundary.
   One shared relay token still gates the relay (per-server tokens are out of scope).
3. **`server_id` chosen per run.** A host points at one verifier for the whole job
   (`RELAY_SERVER_ID` / `--server-id`). Per-batch server selection is out of scope (YAGNI).
4. **One physical CN server per `server_id`.** Each `server_id` is drained by exactly one
   machine, so the manifest claim is never contended — no work-stealing race to harden.
   Multiple machines sharing one `server_id` is unsupported (give each its own id).
5. **Back-compatible.** `server_id == ""` ⇒ today's single-segment, host-keyed code queues and
   today's drain-all behavior ⇒ existing single-server deployments and tests untouched.

## 3. Architecture

```
HOST a  ─ code_queue:S1:a / code_ctrl:S1:a ─┐
HOST b  ─ code_queue:S1:b / code_ctrl:S1:b ─┼─►  RELAY VPS  ─►  SERVER S1 (drains code_ctrl:S1:*)
HOST c  ─ code_queue:S2:c / code_ctrl:S2:c ─┘   (pattern-          SERVER S2 (drains code_ctrl:S2:*)
                                                 whitelisted
                                                 queues)
SERVER S1 verifies a,b ─ result_queue:a / result_ctrl:a ─► HOST a
                       ─ result_queue:b / result_ctrl:b ─► HOST b
SERVER S2 verifies c   ─ result_queue:c / result_ctrl:c ─► HOST c
```

Each generator's `round_driver`/`relay_batch`/`track.db` are unchanged except the **code**
queue names gain a `server_id` segment. The drainer is parameterized by its own `server_id`
and scopes discovery to `code_ctrl:{server_id}:*`.

## 4. Queue naming + relay changes

Queue-name grammar (code side): `code_queue:{server_id}:{host_id}` /
`code_ctrl:{server_id}:{host_id}`, where each id matches `[A-Za-z0-9_-]{1,64}` (no `:`, no
spaces). Result side stays `result_queue:{host_id}` / `result_ctrl:{host_id}`. Legacy
single-segment (`code_queue:{host_id}`, …) and the four bare bases remain valid.

- **`shim.py` — widen the validator.** Replace the single-optional-segment regex with one that
  accepts an **optional second segment**:
  `^(code_queue|code_ctrl|result_queue|result_ctrl):[A-Za-z0-9_-]{1,64}(:[A-Za-z0-9_-]{1,64})?$`
  (the four bare bases still accepted). Used at every `/enqueue`, `/dequeue`,
  `/stream_dequeue`. Preserves the security property (only the four logical bases; segments
  constrained to the safe charset; at most two segments). Allowing a second segment on the
  result bases too is harmless — clients control what they enqueue — and keeps it one regex.
- **`/stats` — unchanged.** It already does `SELECT qname, COUNT(*) FROM q GROUP BY qname`
  filtered through `is_allowed_queue`, so two-segment queues surface for discovery
  automatically. The four bare bases stay included at 0 for back-compat.
- **No new endpoints, no auth change, no schema change.** `deploy.sh` redeploys as usual.
  `_queue_versions` already uses `.get(q, 0)`, so namespaced names default to version 0.

## 5. GB10 client + host/server config

- **`relay_batch.py`** — add a code-side name builder that takes both ids with three cases:

  ```python
  def code_q(base, server_id, host_id):
      if server_id:                      # server-addressed (host_id required, validated)
          return f"{base}:{server_id}:{host_id}"
      if host_id:                        # legacy single-segment, host-keyed
          return f"{base}:{host_id}"
      return base                        # full legacy bare name
  ```

  **Precondition:** a non-empty `server_id` requires a non-empty `host_id` (a server-addressed
  batch always has an originating host). Setting `server_id` with `host_id == ""` is rejected
  by a guard, because `code_queue:{server}:` is an invalid (empty-segment) queue name and a
  one-segment `code_queue:{server}` would be ambiguous with the legacy host-keyed form. The
  existing `q(base, host_id)` stays for the **result** side. `commit_batch(relay, db, batch_id,
  round_k, tasks, host_id="", server_id="")` enqueues code to `code_q(CODE_QUEUE, server, host)`
  and the manifest to `code_q(CODE_CTRL, server, host)`, with `host_id` and `server_id` added
  to the manifest fields. `results_ready(relay, host_id="")` and `drain_results(relay, wait,
  host_id="")` are **unchanged** (result side keyed by host only). `reset_relay_batch(relay,
  host_id="", server_id="")` drains `code_q(CODE_CTRL, server, host)` +
  `code_q(CODE_QUEUE, server, host)`. `validate_host_id` already guards the charset; add a
  matching `validate_server_id` (same charset) and the `server_id ⇒ host_id` precondition check.
- **`round_driver.py`** — `ctx` gains `"server_id"`. `generate_and_commit_round` passes
  `ctx["server_id"]` into `commit_batch`. `collect_and_apply_round` is **unchanged** — it reads
  `result_ctrl:{host}` / `result_queue:{host}` and still filters applied verdicts to this
  batch's `task_id`s, so isolation holds.
- **CLI/launcher** — `run_round_batch.py` gains `--server-id`, default env `RELAY_SERVER_ID`,
  else `""`. `run_round_batch.sh` passes `RELAY_SERVER_ID` through. Unset ⇒ legacy names ⇒
  unchanged single-server behavior. Multi-server users set the **target** verifier's
  `RELAY_SERVER_ID` on the host.
- **`track.db`** stays local and `task_id`-keyed; no change.

## 6. CN drainer — server-scoped discovery + per-(server,host) recovery

- **The drainer reads its own `RELAY_SERVER_ID`** (its identity) from `make_relay_from_env`'s
  environment (added to `.relay.env` / `.relay.env.example`).
- **`discover_pending_hosts(relay, server_id="")`** — from `relay.stats()`, return the hosts
  with a complete batch waiting, **scoped to this server**:
  - `server_id == ""` (legacy): match one-segment `code_ctrl:{host}` (count > 0) and bare
    `code_ctrl`; **must not** match any two-segment `code_ctrl:{server}:{host}` (those belong
    to a namespaced server).
  - `server_id == "S1"`: match only `code_ctrl:S1:{host}` (count > 0); never one-segment or
    another server's queues.
  Strict on segment count both ways → no cross-server pickup. Sorted for determinism.
- **`drain_host_once(relay, host_id="", server_id="", ...)`** — the existing body
  parameterized by `(server_id, host_id)`: reads `code_q(code_ctrl, server, host)` /
  `code_q(code_queue, server, host)`, writes `result_queue:{host}` / `result_ctrl:{host}`
  (host-keyed, unchanged). Each verdict item is tagged with `host_id` (for the host-routed
  flush, as today) **and** `server_id` (provenance). Inflight file keyed per `(server, host)`:
  `.npu_drainer_inflight.{server or 'default'}.{host or 'default'}.json`.
- **`drain_all(relay, server_id="")`** (cron entrypoint) — (1) flush any pending verdicts to
  their per-host `result_queue:{host}` (already host-routed by each item's embedded `host_id`);
  (2) resume any per-`(server,host)` inflight files **for this server**; (3)
  `for host in discover_pending_hosts(relay, server_id): drain_host_once(relay, host, server_id)`.
  Returns a per-host summary. `flock` still prevents overlapping passes on that machine.
- **`run_npu_drainer.sh`** — sources `.relay.env` (now also setting `RELAY_SERVER_ID`) and
  exports it; otherwise unchanged (still drains once and exits).

## 7. Failure handling + invariants

- **Cross-server isolation:** a drain only ever touches `code_*:{its server_id}:*` and the
  per-host `result_*:{host}` queues; it cannot read or write another server's code channel.
- **Batch barrier preserved under concurrency:** the `host_id` sub-segment keeps each host's
  batch to a server in its own FIFO, so `dequeue` exactly `count` items is correct even when
  many hosts target one server at once.
- **Claim is uncontended:** one physical server per `server_id` ⇒ the manifest
  `dequeue(code_ctrl:{server}:{host})` is never raced. Defensive guard: if the manifest comes
  back `None` (e.g. accidental duplicate `server_id`), treat the host as idle rather than
  crashing on `manifest["count"]`.
- **Crash recovery (addressed-model tradeoff):** a CN server dying mid-batch recovers from its
  **local** per-`(server,host)` inflight file on its next cron tick. Because the batch is
  *addressed* to that `server_id`, no other server picks it up — recovery is that server
  returning, with GB10's `--round-timeout` regeneration as the existing backstop. (Re-routing
  a dead server's batch to another server is out of scope — see §10.)
- **Orphan-safe collect** (from the batch pipeline) is unchanged and applies per host — a prior
  round's orphan results on `result_queue:{host}` are discarded by `task_id` membership.
- **Proxy/link blips** are handled exactly as before, now per server; one server's flap does
  not affect another or any host.

## 8. Components

| Side | Change |
|---|---|
| **Relay** | `shim.py`: widen `is_allowed_queue` regex to an optional 2nd segment. `/stats` unchanged. `deploy.sh` redeploy. |
| **GB10** | `relay_batch.py`: `server_id` param + `code_q()` builder (result side unchanged); manifest carries `host_id`+`server_id`. `round_driver.py`: `ctx["server_id"]` threaded into commit. `run_round_batch.py`/`.sh`: `--server-id`/`RELAY_SERVER_ID`. |
| **CN** | `npu_batch_drainer.py`: `server_id`-scoped `discover_pending_hosts`, `drain_host_once`/`drain_all` parameterized by `server_id`, per-`(server,host)` inflight, `server_id` provenance tag, `None`-manifest guard. `run_npu_drainer.sh`: export `RELAY_SERVER_ID`. `.relay.env.example`: document it. |

## 9. Testing

- **Relay:** the widened `is_allowed_queue` accepts the four bares, one-segment
  `code_queue:gb10a`, and two-segment `code_queue:S1:gb10a`; rejects `evil:q`, three segments
  (`code_queue:S1:a:b`), empty segments (`code_queue::a`, `code_queue:S1:`), bad chars, and a
  >64-char id; `/stats` reports a live two-segment queue and omits a drained-empty one.
- **`relay_batch`:** server-namespaced commit/drain round-trip (`server_id="S1"`,
  `host_id="a"`) targets `code_queue:S1:a` / `code_ctrl:S1:a` and reads results from
  `result_queue:a`; `server_id=""` with `host_id="a"` falls back to one-segment
  `code_queue:a` (existing host tests still pass); `server_id=""`, `host_id=""` is full legacy
  bare names; `validate` rejects bad `server_id`; the `server_id` set with empty `host_id`
  precondition raises.
- **`round_driver`:** single-server path unchanged; a server-addressed run commits on
  `code_*:S1:host` and collects from `result_*:host`.
- **Drainer:** `discover_pending_hosts(relay, "S1")` finds only S1's hosts and never
  one-segment or S2's queues; legacy `discover_pending_hosts(relay, "")` finds only
  one-segment/bare and never two-segment; `drain_all(relay, "S1")` routes each host's verdicts
  to its own `result_queue:{host}` + `result_ctrl:{host}`; per-`(server,host)` inflight resume
  after a simulated mid-host crash; `None`-manifest guard returns idle instead of raising.
- **Headline mesh test:** hosts `a`,`b` address `S1` and host `c` addresses `S2` over one
  `FakeRelay`; `drain_all(relay,"S1")` serves `a`,`b` only, `drain_all(relay,"S2")` serves `c`
  only; each host's `collect_and_apply_round` applies **only its own** verdicts and never sees
  another host's or another server's (no cross-pickup, correct `(server,host,task)` mapping).

## 10. Scope

**In scope:** the relay grammar widening, `server_id` threaded through the GB10 client + round
driver + CLI, the drainer's server-scoped discovery + per-`(server,host)` inflight + provenance
tag + `None`-manifest guard, tests, and docs.
**Out of scope (YAGNI):** per-batch server selection (per-run is enough); multiple physical
machines sharing one `server_id` / work-stealing within a server; re-routing a dead server's
in-flight batch to a live server (GB10 round-timeout regeneration is the backstop); per-server
auth tokens (one shared token still gates the relay); cross-server global ordering (only
per-host batch order is required).

## 11. Docs to update on landing

- `docs/round-batch-pipeline-usage.md`: add a "Multiple CN verifiers (server_id routing)"
  section — set `RELAY_SERVER_ID` to the **target** verifier on the host, and to its **own
  identity** on each CN drainer; results route home by `host_id` automatically.
- `docs/distributed-inference-verification.md`: note the `server_id` routing layer above
  per-host namespacing.
- `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md`: `RELAY_SERVER_ID` in `.relay.env`.
