# Multi-host relay fan-in (per-host queue namespacing)

**Date:** 2026-06-23
**Status:** Design approved, pending spec review → implementation plan
**Builds on:** the round-based batch (BSP) relay pipeline
(`docs/superpowers/specs/2026-06-22-relay-batch-bsp-pipeline-design.md`). This is an additive
extension; single-host behavior is preserved unchanged.

---

## 1. Problem

The batch pipeline's four relay queues (`code_queue`, `code_ctrl`, `result_queue`,
`result_ctrl`) are a **single shared FIFO channel** with a single-generator,
single-batch-in-flight assumption. Two GB10 generators against the same relay would steal
each other's results and interleave manifests. We want **multiple generators to share one
relay concurrently**, with each verdict mapped back to the originating host, keyed
unambiguously by `(host_id, task_id)`.

**Goal:** N generators fan in to one relay + one CN drainer; results route back per host;
`(host_id, task_id)` is the ordered mapping key; adding a host needs no relay redeploy;
single-host deployments are untouched.

## 2. Decisions (locked during brainstorming)

1. **Full per-host namespacing (Approach A).** Every queue carries a `:{host_id}` suffix.
   Each generator touches only its own four queues; the drainer routes each verdict to the
   originating host's result channel.
2. **Dynamic host registry.** The relay accepts any `{base}:{host_id}` by pattern; the
   drainer discovers active hosts from `/stats`. Add/rename/remove a host by giving a GB10 a
   unique `host_id` — zero relay or drainer changes.
3. **`(host_id, task_id)` mapping.** `task_id` is already unique within a host's `track.db`;
   the per-host channel removes cross-host confusion. Per-host FIFO order is preserved by the
   relay + the orphan-safe collect. No new ordering machinery is needed.
4. **Fairness is automatic.** Each host obeys single-batch-in-flight, so at any moment a host
   has at most one batch waiting; a drain pass that serves every pending host once cannot
   starve anyone.
5. **Back-compatible.** `host_id == ""` ⇒ bare legacy names ⇒ today's exact single-host
   behavior. The relay still accepts the bare names.

## 3. Architecture

```
GB10 host "A"  ─ code_queue:A / code_ctrl:A ─┐
                                              ├─►  Relay VPS (pattern-whitelisted queues)
GB10 host "B"  ─ code_queue:B / code_ctrl:B ─┘            │
                                                          ▼
                                       CN drainer (cron): GET /stats →
                                       for each host h with code_ctrl:h > 0:
                                         drain batch h → verify on NPU →
                                         push to result_queue:h + result_ctrl:h
GB10 host "A"  ◄─ result_queue:A / result_ctrl:A ─  (A drains only its own)
GB10 host "B"  ◄─ result_queue:B / result_ctrl:B ─  (B drains only its own)
```

Each generator's `round_driver`/`relay_batch`/`track.db` are unchanged except every queue
name carries its `host_id`. The drainer gains an outer per-host loop.

## 4. Queue naming + relay changes

Queue name grammar: `{base}` or `{base}:{host_id}`, where
`base ∈ {code_queue, code_ctrl, result_queue, result_ctrl}` and
`host_id` matches `[A-Za-z0-9_-]{1,64}` (no `:`, no spaces).

- **`shim.py` — `ALLOWED_QUEUES` → a validator.** Replace the fixed-set membership test with
  `is_allowed_queue(name)`: accept if `name` is one of the four bare bases, **or** matches
  `^(code_queue|code_ctrl|result_queue|result_ctrl):[A-Za-z0-9_-]{1,64}$`. Used at every
  `/enqueue`, `/dequeue`, `/stream_dequeue`. Preserves the security property (only these four
  logical queues; arbitrary host suffix). Namespaced queues are created lazily in SQLite on
  first enqueue; `_queue_versions` already uses `.get(q, 0)` so unknown names default to 0.
- **`/stats` — report live queues.** Change from `{q: qlen(q) for q in ALLOWED_QUEUES}` to a
  `SELECT qname, COUNT(*) FROM q GROUP BY qname` so the response lists every queue currently
  holding items (drained-empty queues drop out, which is correct — no pending batch). The
  four bare bases are always included (0 when empty) for back-compat with existing callers.
- **No new endpoints, no auth change, no schema change.** `deploy.sh` redeploys as usual.

## 5. GB10 client + host_id config

- **`relay_batch.py`** — every function (`commit_batch`, `results_ready`, `drain_results`,
  `reset_relay_batch`) gains a `host_id=""` parameter. A helper
  `q(base, host_id) -> base if not host_id else f"{base}:{host_id}"` builds the names. A
  `validate_host_id(host_id)` guard rejects anything outside `[A-Za-z0-9_-]{1,64}` (empty is
  allowed = legacy). Round-trip and reset operate on the host's four queues only.
- **`round_driver.py`** — `ctx` gains `"host_id"`. `generate_and_commit_round` and the
  orphan-safe `collect_and_apply_round` pass `ctx["host_id"]` into every relay call and read
  `result_ctrl:{host}` / `result_queue:{host}` from `/stats`. The collect still filters
  applied results to this batch's `task_id`s, so isolation holds even within a host.
- **CLI/launcher** — `run_round_batch.py` gains `--host-id`, defaulting to env
  `RELAY_HOST_ID`, else `""`. `run_round_batch.sh` passes `RELAY_HOST_ID` through. Unset ⇒
  bare names ⇒ unchanged single-host behavior. Multi-host users set a unique
  `RELAY_HOST_ID` per machine.
- **`track.db`** stays local and `task_id`-keyed; no change. (Two hosts running the same
  problem set would each have their own DB and their own `{problem}#r{round}` task_ids in
  separate channels — no collision because the channel is namespaced.)

## 6. CN drainer — multi-host loop + per-host crash recovery

- **`discover_pending_hosts(relay) -> list[str]`** — from `relay.stats()`, collect every
  `host_id` for which `code_ctrl:{host_id}` has count > 0; include `""` if bare `code_ctrl`
  has a batch. Sorted for determinism.
- **`drain_host_once(relay, host_id, ...)`** — the existing `drain_once` body, parameterized
  by `host_id`: reads `code_ctrl:{host}` / `code_queue:{host}`, writes `result_queue:{host}`
  / `result_ctrl:{host}`. Inflight file is `.npu_drainer_inflight.{host}.json`
  (`""` → `.npu_drainer_inflight.default.json`). Each result item is tagged with `host_id`.
- **`drain_all(relay, ...)`** (new cron entrypoint, replaces `drain_once` in `main`) —
  (1) flush any pending verdicts to their per-host `result_queue:{host}` (route by each
  item's `host_id`); (2) resume any per-host inflight files; (3)
  `for host in discover_pending_hosts(relay): drain_host_once(relay, host)`. Returns a
  per-host summary. The NPU verifies serially, so hosts are handled in turn within one pass;
  `flock` still prevents overlapping passes.
- **Per-host crash safety** — inflight + pending are per host. A crash after host A completes
  and mid-host B resumes B on the next pass (flush B's saved verdicts, finish B's inflight)
  without touching A. The orphan-safe collect on the GB10 side already tolerates the
  resulting at-least-once re-push.

## 7. Failure handling + invariants

- **Cross-host isolation:** a host's drain only ever touches `*:{that host}` queues; it
  cannot read or write another host's channel.
- **Single-batch-in-flight is now per host** (each host's `run_round_batch` enforces it for
  its own channel). The relay-wide invariant becomes "≤1 batch in flight per host."
- **Orphan-safe collect** (from the batch pipeline) is unchanged and applies per host — a
  prior round's orphan results on `result_queue:{host}` are discarded by `task_id` membership.
- **`reset_relay_batch(relay, host_id)`** drains `code_ctrl:{host}` + `code_queue:{host}`
  only — the per-host reset primitive.
- **Proxy/link blips** are handled exactly as before, now per host; one host's flap does not
  affect another.

## 8. Components

| Side | Change |
|---|---|
| **Relay** | `shim.py`: `ALLOWED_QUEUES` set → `is_allowed_queue()` pattern validator; `/stats` reports live queues. `deploy.sh` redeploy. |
| **GB10** | `relay_batch.py`: `host_id` param + `q()`/`validate_host_id()` helpers. `round_driver.py`: `ctx["host_id"]` threaded through. `run_round_batch.py`/`.sh`: `--host-id`/`RELAY_HOST_ID`. |
| **CN** | `npu_batch_drainer.py`: `discover_pending_hosts`, `drain_host_once` (parameterized), `drain_all` (per-host loop), per-host inflight + host-tagged result items + host-routed flush. `run_npu_drainer.sh` unchanged (still calls the drainer once). |

## 9. Testing

- **Relay:** `is_allowed_queue` accepts the four bares + `code_queue:gb10a`; rejects
  `evil:q`, `code_queue:bad:name`, `code_queue:` (empty host), and a >64-char host;
  `/stats` reports a live namespaced queue and omits a drained-empty one.
- **`relay_batch`:** namespaced commit/drain round-trip (`host_id="gb10a"`) targets only
  `*:gb10a`; `host_id=""` falls back to bare names (existing tests still pass);
  `validate_host_id` rejects bad ids.
- **`round_driver`:** single-host path unchanged; a host-namespaced run commits/collects on
  its own channel.
- **Drainer:** `discover_pending_hosts` finds the right hosts from a `/stats` dict;
  `drain_all` over two hosts routes each host's verdicts to its own `result_queue:{host}` +
  `result_ctrl:{host}`; per-host inflight resume after a simulated mid-host-B crash.
- **Headline multi-host test:** hosts A and B each commit a batch over one `FakeRelay`; one
  `drain_all` pass serves both; each host's `collect_and_apply_round` applies **only its
  own** verdicts and never sees the other's (no cross-pickup, correct `(host,task)` mapping).

## 10. Scope

**In scope:** per-host queue namespacing across relay validator + `/stats`, GB10 client +
round driver + CLI, the drainer's multi-host loop + per-host crash recovery, and tests.
**Out of scope (YAGNI):** per-host auth/tokens (one shared token still gates the relay);
priority/QoS between hosts; cross-host global ordering (only per-host order is required);
auto-assigning `host_id` (operator sets it explicitly).

## 11. Docs to update on landing

- `docs/round-batch-pipeline-usage.md`: add a "Running multiple generators" section
  (`RELAY_HOST_ID` per machine; the drainer serves all hosts automatically).
- `docs/distributed-inference-verification.md`: note the per-host queue namespacing.
