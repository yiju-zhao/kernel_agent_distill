# Cross-site relay: round-based batch (BSP) pipeline

**Date:** 2026-06-22
**Status:** Design approved, pending spec review → implementation plan
**Supersedes (operationally):** the per-task synchronous relay flow in
`docs/distributed-inference-verification.md` §2 and the long-lived CN daemon
(`sandbox/npu-kernelgym/npu_verify_worker.py`). Those stay working for back-compat;
the batch path is a new opt-in driver.

---

## 1. Problem

The current cross-site verification loop (GB10 generator ↔ HK relay VPS ↔ China NPU
verifier) requires the **China side to hold a stable connection continuously** while GB10
grinds through ~139 problems at ~2 h each (xhigh). Over hours-to-days the Huawei corporate
MITM proxy session expires / changes address / resets (407/504/reset), so a long-lived CN
poller is inherently flaky. The current worker mitigates blips (`error_sleep`, env reload,
`pending_dir`, stream retry) but cannot escape the core requirement: *be online and reactive
for the whole job*.

**Goal:** restructure the pipeline so the CN link only has to survive **minutes per round**,
not days — while preserving GEAK's feedback-driven iterative refinement and guaranteeing
strict **1:1 `task_id` alignment** across the gateway.

## 2. Decisions (locked during brainstorming)

1. **Feedback model = round-based BSP** (bulk-synchronous parallel across problems). A
   "round" advances every still-open problem by one generation step; verdicts from round *k*
   feed round *k+1*. GB10 never blocks on CN mid-round.
2. **Transport = the existing HTTPS relay; no cross-site Redis.** `docs/distributed-inference-verification.md`
   §3/§6 proved Redis/frp tunnels are reset by the Huawei MITM gateway; only ordinary
   HTTPS-to-a-hostname survives. We add batch *framing* on top of the proven relay, not a new
   transport.
3. **CN trigger = cron + cheap readiness flag, drain-once-and-exit.** CN is fully offline
   between batches. Its cron makes one fast `GET /stats`; if no batch is waiting it exits
   immediately; if one is, it drains the whole batch, pushes all results, and exits.
4. **Within a round, all generation completes before anything ships.** During generation the
   relay/CN link is idle; it is touched only for the brief commit + the brief result-drain.

## 3. Architecture

```
ROUND k  (GB10 drives; CN is offline until its cron fires)
─────────────────────────────────────────────────────────────────────
GB10 round-driver (bash + python)
  1. open_problems = DB.where(status == open)
  2. for p in open_problems: generate 1 candidate using p's latest verdict (feedback)
                              [all generation finishes locally before any ship]
  3. DB.insert tasks(batch_id=k, task_id, problem_id, round=k, status=submitted)
  4. enqueue K tasks → code_queue ; enqueue manifest{k,K,ids} → code_ctrl   ← barrier LAST
  5. poll /stats until result_ctrl>0 ; drain K results ; DB.update(verdict)  ← reconcile 1:1
  6. resubmit any task_id still 'submitted' after round_timeout (lost-in-relay safety net)
  7. apply verdicts → recompute open_problems ; k+1
     (stop: all solved | max_rounds | no-progress)

CN drainer (cron every 2–5 min, drain-once-exit; flock to prevent overlap)
  a. flush pending_dir ; resume any inflight ; GET /stats
  b. code_ctrl==0 ? exit immediately (near-zero connection)
  c. read manifest ; drain exactly K from code_queue ; assert ids==manifest ids
  d. verify all K on local NPU sandbox (reuse eval+mapper+compact+pending_dir)
  e. enqueue K results → result_queue ; manifest → result_ctrl ; exit
```

The relay (`shim.py` HTTPS/SQLite FIFO) and CN's verify/mapper/pending-dir machinery are
reused. New: the GB10 round-driver + tracking DB, the CN drain-once entrypoint, and the
manifest protocol.

## 4. Batch framing protocol (Approach A — control-queue manifests)

Add two whitelisted queues to the relay: `code_ctrl` (GB10→CN batch announcements) and
`result_ctrl` (CN→GB10 batch completion). Data queues (`code_queue`, `result_queue`) stay
pure FIFO of individual items; control queues carry **manifests**.

**Manifest shape** (one JSON item):
```json
{ "batch_id": "<round-or-recovery id>", "round": k, "count": K,
  "task_ids": ["p0017#r3", "p0042#r3", ...], "kind": "code" | "result",
  "discrepancy": null }     // CN sets discrepancy if drained ids != manifest ids
```

**Commit (GB10), order matters:** enqueue the K task items to `code_queue` first, then write
the manifest to `code_ctrl` **last**. The manifest's presence is the atomic signal "all K
tasks are already on the queue" — it is simultaneously:
- the **readiness flag** (CN sees it via a single `GET /stats`: `code_ctrl > 0`),
- the **batch barrier** (CN drains exactly `count` items, no partial-drain race), and
- the **1:1 alignment record** (validated on both ends against `task_ids`).

**Drain (CN):** read the `code_ctrl` manifest; dequeue exactly `count` from `code_queue`;
assert the drained `task_id` set equals the manifest set (record any `discrepancy`); verify;
enqueue K results to `result_queue`; write the `result_ctrl` manifest last; exit.

**Reconcile (GB10):** poll `/stats` for `result_ctrl > 0`; read the result manifest; drain
`count` from `result_queue`; apply each verdict to the DB by `task_id`; any manifest
`task_id` with no verdict, or any `discrepancy`, drives a targeted resubmit.

Task item shape (unchanged from today, plus batch tag):
`{task_id, batch_id, reference_code, kernel_code, entry_point, backend, reference_backend}`.
Result item shape: the existing compacted verdict + `{task_id, batch_id}`.

**Why not the alternatives:** *in-band sentinel* (no new queues) makes the readiness flag
ambiguous (`code_queue>0` ≠ complete batch) and partial-drain recovery fiddly under
destructive dequeue. *Batch-as-one-item* is trivially atomic but bundles many kernel sources
into one JSON blob, risking proxy/WAF body-size limits through the gateway (the codebase
already fights per-item payload size via `MAX_RELAY_TEXT`). Approach A keeps each item small
and independent while the manifest gives the barrier.

## 5. Tracking DB (the 1:1 guarantee + suspend/resume)

SQLite on GB10 (small, queryable). The bulky per-problem GEAK conversation lives in a
per-problem state file (matches the existing "transcript = done" convention); the DB holds
alignment, status, and verdicts.

```sql
-- per-problem GEAK state, suspended/resumed across the barrier
problems(problem_id PK, name, status,            -- open | solved | exhausted
         round, best_speedup, best_kernel,
         state_path,                              -- → messages/transcript JSON file
         solved_at)

batches(batch_id PK, round, status,              -- building | committed | reconciled
        n_tasks, committed_at, results_done_at)

tasks(task_id PK, batch_id, problem_id, round,
      status,                                     -- submitted | verified | lost
      verdict_json, enqueued,                     -- enqueued: relay-write succeeded
      submitted_at, verified_at)
```

- `task_id = "{problem_id}#r{round}"`; recovery retries append `.{n}`. Globally unique; the
  join key on **both** ends.
- **Commit order = DB before relay.** Insert task rows (status=submitted) → enqueue each task
  (set `enqueued=true` on success) → write the `code_ctrl` manifest last. A crash after DB
  but before relay is recoverable (see §6).
- **Idempotent result apply:** `UPDATE tasks SET status=verified, verdict_json=?
  WHERE task_id=? AND status!='verified'`. Re-applying a verdict is a no-op; an unknown
  `task_id` is logged and ignored (stale).
- **Round advance:** after reconcile, apply each problem's verdict → update `problems`
  (solved? new best? append verdict as feedback into the state file). `open_problems` =
  `status='open'`. Stop the whole run when no problems are open, `max_rounds` is hit, or a
  no-progress round (no problem improved and none newly solved).

## 6. Invariants & failure handling

**Invariant — at most one batch in flight on the relay.** GB10 never commits round *k+1*
until round *k* is reconciled. This is both the BSP barrier and a correctness lever: it makes
`/stats` counts unambiguous and lets "drain `code_queue` to empty" be a safe reset primitive.

| Failure | Handling |
|---|---|
| **CN dies mid-drain** (task already destructively dequeued) | CN writes dequeued tasks to a local **inflight file** immediately on dequeue, and saves verdicts to the existing **`pending_dir`** before pushing. Next cron: flush pending → resume inflight → then check for a new batch. An already-popped task is never silently dropped on the CN side. |
| **Lost in the relay gap** (residual window before inflight write) | After `round_timeout`, any task still `status=submitted` with no verdict is marked `lost` and **resubmitted** as a recovery mini-batch (own manifest, new `task_id` suffix, bounded retries, default 2). |
| **CN never runs / link down** | GB10 does **not** regenerate — the committed batch is durable in the relay's SQLite. GB10's result-wait is itself a resumable cron-poll; when CN finally fires it drains. Generation work is never thrown away. |
| **GB10 crash mid-commit** | Manifest-written-last + single-batch invariant ⇒ deterministic recovery: manifest present → proceed to reconcile; manifest absent + partial items on `code_queue` → drain-to-empty reset, re-commit the batch fresh. |
| **Manifest / count / id mismatch** | CN records `discrepancy` in the result manifest; GB10 resubmits the missing `task_ids`. |
| **Proxy 407/504/reset during a drain or poll** | Same as today: short retry + env reload; but now the exposure is one short session per cron tick, not a days-long stream. |

## 7. Components

| Side | New | Reused as-is |
|---|---|---|
| **Relay** | `shim.py`: add `code_ctrl`, `result_ctrl` to `ALLOWED_QUEUES`; `deploy.sh` redeploy | the HTTPS/TLS + SQLite FIFO core, token auth, `/stats` |
| **GB10** | `track_db.py` (SQLite schema + reconcile/idempotency helpers); `relay_batch.py` (`commit_batch`, `poll_ready`, `drain_results` over `relay_client.Relay`); `round_driver.py` (BSP scheduler + suspend/resume); `run_round_batch.sh` (detached, resumable bash launcher); extract a `generate_one_candidate(messages, prior_verdict)` step from `geak_loop` | `relay_client.Relay`, Opus generation, `geak.verdicts` classification, `geak.reflector.build_feedback` |
| **CN** | `npu_batch_drainer.py` (drain-once-exit: stats check → manifest → drain K → inflight safety → verify → push results + manifest → exit) + cron wrapper + `flock` | `eval_on_sandbox`, `map_evaluation_result`, `compact_result_item`, `pending_dir`, `load_env_file` (factor the shared helpers out of `npu_verify_worker.py` into a module both import) |

## 8. Testing

- **`track_db`**: apply same result twice (idempotent no-op); missing task → `lost` →
  resubmit; id/count mismatch detection; commit-order recovery (DB row present, relay absent).
- **`relay_batch`**: commit→drain round-trip against an in-process `shim` (reuse the
  `tests/test_shim_server.py` pattern); manifest-last ordering; `poll_ready` via `/stats`.
- **`npu_batch_drainer`**: partial-drain recovery via inflight file; `discrepancy` reporting;
  pending-dir flush on next run.
- **`round_driver`**: 2-round BSP over a fake relay + fake generate/eval, asserting 1:1
  alignment, feedback flow into round 2, and correct stop conditions.

## 9. Scope

**In scope:** the batch framing protocol, GB10 tracking DB + round-driver, CN drain-once
entrypoint, the 2-line `shim.py` change, and tests. Likely **split into two implementation
phases** (independently testable): (1) protocol + DB + drainer + `shim.py`; (2) `round_driver`
+ `geak_loop` suspend/resume refactor.

**Out of scope (YAGNI):** cross-site Redis; changing the relay's FIFO core; multi-batch
concurrency; auto-scaling CN; replacing the per-task `RemoteEvalClient` (kept for back-compat).

## 10. Docs to update on landing

- `docs/distributed-inference-verification.md`: add a "round-based batch mode" section
  alongside the per-task flow.
- `cluster/queue-relay/CHINA_SERVER_RUNBOOK.md`: add the cron drainer setup (flock, env,
  drain-once invocation) beside the existing daemon instructions.
