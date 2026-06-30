# Round-based batch (BSP) relay pipeline — Usage Manual

A from-scratch operator's guide to running the cross-site GPU↔NPU kernel-verification
pipeline in **round-based batch mode**. Assumes a clean setup: nothing started, nothing
configured.

> **What it does / why.** GB10 generates Triton-Ascend kernels with Opus; the China (CN)
> server verifies them on real NPU hardware; verdicts flow back as feedback. The link from
> CN goes through a TLS-decrypting Huawei gateway that only passes ordinary HTTPS to a
> *hostname*, so both sides connect **out** to a small HTTPS queue relay on a Hong Kong VPS.
> Round-based batch mode means: GB10 finishes a whole round of generation locally, ships
> the batch in one shot, and CN drains+verifies the batch in a single short session (minutes)
> instead of holding a connection open for the whole job (days). Background and the
> per-task alternative: `docs/distributed-inference-verification.md`. Design rationale:
> `docs/superpowers/specs/2026-06-22-relay-batch-bsp-pipeline-design.md`.

---

## 1. Topology

```
GB10 (generator)              Relay VPS  47.76.103.20            CN server (verifier)
  run_round_batch.py ──HTTPS(direct, bare IP)──► queue-relay :443 ◄──HTTPS(via corp proxy, ── npu_batch_drainer.py
                                                  (SQLite FIFO,        hostname 47.76.103.20.nip.io)   (cron)
                                                   token auth)
  code_queue   : GB10 enqueue tasks      → CN dequeue
  code_ctrl    : GB10 enqueue manifest   → CN reads (batch barrier / readiness)
  result_queue : CN enqueue verdicts     → GB10 dequeue
  result_ctrl  : CN enqueue manifest     → GB10 reads (batch done)
```

Three machines, three roles. Set them up in this order: **Relay VPS → CN verifier → GB10
generator** (so the relay exists before either end tries to use it).

| Node | Role | Reaches relay via |
|---|---|---|
| **Relay VPS** | Alibaba Cloud HK, public `47.76.103.20`. Runs the queue. | — (it *is* the relay) |
| **CN verifier** | Huawei green zone, NPU hardware. Runs the drainer + NPU sandbox. | corp proxy + hostname `https://47.76.103.20.nip.io` |
| **GB10 generator** | DGX Spark. Runs Opus generation + the round driver. | direct, bare IP `https://47.76.103.20` |

---

## 2. Relay VPS — bring-up (once)

The relay is deployed **from GB10** (which has `ssh vps` configured). It is a stdlib-only
Python HTTPS server backed by SQLite; the only open port the pipeline needs is **443**.

```bash
# on GB10
cd /home/yubaifeng/e84381970/drkernel-lab
bash cluster/queue-relay/deploy.sh
```

`deploy.sh` scp's `shim.py` to the VPS, installs it under `/opt/queue-relay/`, generates a
self-signed cert + a bearer token, installs a `queue-relay` systemd unit, restarts it, and
prints `is-active`, the health check, and the **TOKEN**. Save that token — both ends need it.

> **This redeploy is mandatory for batch mode** even if an older relay is already running:
> batch mode adds the `code_ctrl` and `result_ctrl` queues to the relay's whitelist. Without
> the redeploy, enqueuing a manifest returns `{"error":"unknown queue"}`.

Verify (from anywhere with the token):
```bash
RELAY_TOKEN=$(ssh vps 'sudo cat /opt/queue-relay/token.txt')
curl -ks https://47.76.103.20/health                                   # {"ok": true}
curl -ks -H "Authorization: Bearer $RELAY_TOKEN" https://47.76.103.20/stats
# expect: {"code_ctrl":0,"code_queue":0,"result_ctrl":0,"result_queue":0}
```
If all four queues appear in `/stats`, the relay is batch-ready.

**Token management.** It lives at `/opt/queue-relay/token.txt` (root, 0600). To rotate:
```bash
ssh vps 'sudo bash -c "umask 077; openssl rand -hex 32 > /opt/queue-relay/token.txt"; sudo systemctl restart queue-relay'
# then update RELAY_TOKEN on BOTH ends
```

---

## 3. CN verifier — bring-up (once) + the cron drainer

The CN side needs: the repo subtrees (`sandbox/npu-kernelgym/` + `cluster/queue-relay/`), the
NPU KernelGYM sandbox running, the relay env, and the corporate proxy.

### 3.1 Prerequisites

- **Python** with stdlib only for the relay client; the sandbox brings its own deps. The
  drainer wrapper uses `python3` by default — override with `PY=/home/anaconda3/bin/python3`
  if needed.
- **Corporate proxy.** The CN corp proxy is configured in `cluster/queue-relay/.relay.env`
  (the `http_proxy`/`https_proxy` lines). The drainer re-sources `.relay.env` every tick,
  so if the proxy address rotates, just update that file — no restart needed.
- **NPU KernelGYM sandbox** up locally (default `http://localhost:10907`). Start it per
  `sandbox/npu-kernelgym/README.md` (e.g. `bash sandbox/npu-kernelgym/start_all_with_monitor.sh`).
  Override the URL with `NPU_SANDBOX_URL` if it listens elsewhere.

### 3.2 Relay env

Create `cluster/queue-relay/.relay.env` from the template (`.relay.env.example`):
```bash
cd /path/to/drkernel-lab/cluster/queue-relay
cp .relay.env.example .relay.env
# edit .relay.env:
#   RELAY_URL="https://47.76.103.20.nip.io"   # hostname form — NEVER the bare IP from CN
#   RELAY_TOKEN="<token from the VPS>"
#   http_proxy / https_proxy — corp proxy for CN-side access to the relay
chmod 600 .relay.env
```

Smoke-test the link before scheduling anything:
```bash
source cluster/queue-relay/.relay.env
curl -sk --proxy "$https_proxy" "$RELAY_URL/health" ; echo        # {"ok": true}
```

### 3.3 Run the drainer

The drainer is **drain-once-and-exit**: one `GET /stats`; if no batch is waiting it exits
immediately (near-zero connection); if a batch is waiting it drains the whole thing,
verifies every task on the local NPU sandbox, pushes results + a `result_ctrl` manifest
(written **last**), and exits. A crash mid-drain is recovered from an inflight file on the
next run.

Everything is one script, `cluster/queue-relay/npu_drainer.sh <command>`:
```bash
cd /path/to/drkernel-lab/cluster/queue-relay
bash npu_drainer.sh start 60    # detached background loop, drain every 60s — recommended (no crontab)
bash npu_drainer.sh status      # loop running? + last drain + relay /stats
bash npu_drainer.sh monitor     # tail -f the drain log ($HOME/eason/drainer.log)
bash npu_drainer.sh once        # run one drain now
bash npu_drainer.sh stop        # stop the loop + release any in-flight drain
```
`start` runs `once` in a `setsid` loop (survives logout; **no crontab needed** — important for
locked-down sites where `crontab` is denied), `flock`-guarded against overlap, re-sourcing the
proxy/relay env each tick. That is the entire steady-state CN footprint.

---

## 4. GB10 generator — bring-up + running a job

### 4.1 Prerequisites

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
cd /home/yubaifeng/e84381970/drkernel-lab
```

- **Free the memory.** The `qwen` vLLM container pins ~95 GB and will OOM-kill everything —
  stop it first: `sg docker -c "docker stop qwen"`.
- **Opus proxy** on `:8001` (generation routes through it). Start `serve_opus.py` and point
  the run at it with `OPUS_URL=http://127.0.0.1:8001` (see the Services table in
  `drkernel-lab/CLAUDE.md` for the exact launch line and effort level).
- **Relay env:** `RELAY_URL=https://47.76.103.20` (direct, **no proxy** from GB10) and
  `RELAY_TOKEN=$(ssh vps 'sudo cat /opt/queue-relay/token.txt')`.
- GB10 needs **neither** local Redis nor the local GPU sandbox for this pipeline — all
  verification is remote on the NPU.

### 4.2 Launch a run

Detached + resumable launcher (`PROBLEMS OUT_DIR [LIMIT] [MAX_ROUNDS]`):
```bash
cd /home/yubaifeng/e84381970/drkernel-lab/distill
OPUS_URL=http://127.0.0.1:8001 \
RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<token> \
  bash geak/run_round_batch.sh problems/problems_npu_conv.jsonl results/npu_batch_r1 2 5
```
Start with a small `LIMIT` (e.g. `2`) for a smoke test before a full run. Available problem
sets live in `distill/problems/` (`problems_npu_conv.jsonl`,
`problems_npu_conv10_balanced_hard.jsonl`, …).

Or call the CLI directly for more control:
```bash
OPUS_URL=http://127.0.0.1:8001 RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<token> \
  $PY geak/run_round_batch.py \
    --problems problems/problems_npu_conv.jsonl \
    --out-dir  results/npu_batch_r1 \
    --limit 2 --max-rounds 5 \
    --goal correct          # 'correct' = stop a problem at first strict pass;
                            # 'fast'    = keep refining solved ones for speedup
    --round-timeout 1800    # seconds GB10 waits for a round's results before marking lost
```

### 4.3 What a run produces

Inside `<out-dir>/`:

| Artifact | Contents |
|---|---|
| `track.db` | SQLite tracking DB — the source of truth for `task_id`↔problem↔batch alignment, verdicts, status (`problems`, `batches`, `tasks` tables). |
| `state/<problem_id>.json` | The per-problem GEAK conversation, suspended/resumed across rounds (this is what makes a run resumable). |
| `summary.json` | Final `{solved, open, rounds, lost, discrepancy}`. |

The run is **resumable**: re-launching with the same `--out-dir` continues from the persisted
DB + state files. (Caveat: see §7 — the round *counter* is not yet persisted across a process
restart.)

---

## 5. The round, end to end

1. **GB10** loads `track.db`; for every still-open problem it generates one candidate
   locally (all generation finishes before anything ships).
2. **GB10** commits the batch: enqueues each task to `code_queue`, then writes a manifest to
   `code_ctrl` **last**. The manifest's presence means "all tasks are already queued."
3. **CN cron** fires, sees `code_ctrl > 0`, drains the whole batch, verifies each on the NPU
   sandbox, pushes verdicts to `result_queue`, then a manifest to `result_ctrl` **last**.
4. **GB10** sees `result_ctrl > 0`, drains the results, applies each verdict to `track.db`
   by `task_id` (idempotent), and advances every problem to the next round.
5. Repeat until all problems are solved, `--max-rounds` is hit, or no progress.

Between batches all four queues sit at 0. At most one batch is ever in flight.

---

## 6. Monitoring

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10

# Progress from the tracking DB
$PY - <<'EOF'
import sqlite3
c = sqlite3.connect("distill/results/npu_batch_r1/track.db")
print("problems:", dict(c.execute("select status,count(*) from problems group by status")))
print("tasks:   ", dict(c.execute("select status,count(*) from tasks group by status")))
EOF

# Relay queue depths (one call shows all four queues)
RELAY_TOKEN=<token> $PY cluster/queue-relay/relay_client.py stats

# GB10 run log (final summary.json is written at the end)
tail -f distill/logs/npu_batch_r1.log

# CN drainer log
tail -f "$HOME/eason/drainer.log"     # on the CN host
```

Healthy signs: `code_ctrl`/`result_ctrl` flip 0→1→0 each round; `tasks` move
`submitted → verified`; `problems` accumulate `solved`. `lost`/`discrepancy` counts in
`summary.json` being non-zero means the link flapped during a round (the system self-heals
by regenerating next round, but it's worth noticing — see §8).

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `{"error":"unknown queue"}` on enqueue | Relay not redeployed for batch mode → `bash cluster/queue-relay/deploy.sh` (§2). |
| `curl` to relay returns `302 …proxycontrolwarn…` (CN) | Used the bare IP, or `https_proxy` is not set → use the `…nip.io` hostname and `source cluster/queue-relay/.relay.env`. |
| `{"error":"unauthorized"}` / HTTP 401 | `RELAY_TOKEN` missing or stale on one end → re-read it from the VPS and update both ends. |
| `Could not resolve host …nip.io` (CN) | `https_proxy` empty → check the `http_proxy`/`https_proxy` lines in `cluster/queue-relay/.relay.env` and re-source it. |
| `Connection refused` to the proxy port (CN) | Corp proxy session expired/rotated → update the `https_proxy` line in `cluster/queue-relay/.relay.env`; the drainer re-sources it each tick, no restart needed. |
| `[drainer] .relay.env not found` | Create `cluster/queue-relay/.relay.env` from the example (§3.2). |
| Connection timeout (proxy works) | `queue-relay` service down on the VPS → `ssh vps 'systemctl restart queue-relay'`. |
| GB10 run dies with no traceback / SIGKILL | `qwen` docker still up → `sg docker -c "docker stop qwen"` and rerun. |
| Generation hangs / `ask` errors | Opus proxy (`:8001`) not up or `OPUS_URL` unset → start `serve_opus.py`, set `OPUS_URL`. |
| `summary.json` shows everything `open`, nothing `solved` | CN drainer not running / not reaching the relay → check the cron + `drainer.log` + the §3.2 smoke test. |
| Drainer says `idle` forever but GB10 committed a batch | `code_ctrl` enqueue never landed (GB10 relay error), or CN is hitting a different relay/token → compare `/stats` from both ends. |

Boundary rule of thumb: query `/stats` from **both** ends with the token. If GB10 sees
`code_ctrl=1` but CN sees `code_ctrl=0`, the two ends are talking to different relays/tokens.

---

## 8. Known limitations (current)

These are deferred follow-ups, not bugs in the happy path:

- **Round counter is per-process.** `run_round_batch` numbers rounds `r0, r1, …` from the
  start of the process; a GB10 *restart* begins again at `r0` and re-uses `r0` task_ids.
  Per-problem *conversation* state persists and solved problems stay solved, but it is
  cleanest to let a run finish rather than restart it mid-flight.
- **Lost tasks regenerate, they don't resubmit.** When a round's results are lost (link
  flap), those task_ids are marked `lost`, surfaced in `summary.json`, and the problems are
  retried with a *fresh* candidate next round. Automatic `.{n}` recovery-mini-batch
  resubmission of the exact same candidate is not yet implemented.
- **No automatic startup reset.** `reset_relay_batch` exists but is not wired into startup;
  if a GB10 process is killed mid-commit, clear stale items manually before relaunching
  (drain `code_ctrl` + `code_queue`).

The result-collection path **is** hardened against a link reset during the result push: a
prior round's orphaned/duplicate results are detected by `task_id` and discarded rather than
applied to the wrong round (regression-tested), so the pipeline does not silently desync.

---

## 8a. Running multiple generators (multi-host fan-in)

Several GB10s can share one relay + one CN drainer at once. Give each generator a
unique `RELAY_HOST_ID`; that namespaces its relay queues (`code_queue:{id}`, …), so
results route back only to it. `(host_id, task_id)` is the mapping key.

```bash
# GB10 "a"
RELAY_HOST_ID=gb10a OPUS_URL=http://127.0.0.1:8001 \
RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<token> \
  bash geak/run_round_batch.sh problems/problems_npu_conv.jsonl results/run_a 2 5
# GB10 "b" (a different machine)
RELAY_HOST_ID=gb10b ... bash geak/run_round_batch.sh problems/problems_npu_conv.jsonl results/run_b 2 5
```

The CN drainer needs **no change** — `npu_batch_drainer.py` discovers active hosts from
`/stats` each pass and drains every host's batch in turn (the NPU verifies serially; each
host has at most one batch in flight, so no host is starved). `host_id` must match
`[A-Za-z0-9_-]{1,64}` and be unique per machine. Omitting `RELAY_HOST_ID` uses the legacy
single-host bare queues — so a lone generator behaves exactly as before. The relay must be
redeployed once (`bash cluster/queue-relay/deploy.sh`) to accept the namespaced queues.

---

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

# CN verifier "S1" (.relay.env sets RELAY_SERVER_ID=S1); start the drainer the usual way:
#   bash cluster/queue-relay/npu_drainer.sh start 60      # detached loop, no crontab
# CN verifier "S2" runs the same drainer with RELAY_SERVER_ID=S2 in its own .relay.env.
```

Rules: setting `RELAY_SERVER_ID` on a host **requires** `RELAY_HOST_ID` too. `server_id`
matches `[A-Za-z0-9_-]{1,64}` and must be unique per CN server. Omitting `RELAY_SERVER_ID`
everywhere is legacy single-server mode (bare/one-segment queues) — unchanged. One physical CN
server per `server_id` (the manifest claim is uncontended); a server that dies mid-batch
recovers from its local inflight file on its next drain-loop tick, with the GB10 `--round-timeout`
regeneration as the backstop. The relay must be redeployed once
(`bash cluster/queue-relay/deploy.sh`) to accept the two-segment queues.

---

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

---

## 9. Quick reference

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
REPO=/home/yubaifeng/e84381970/drkernel-lab

# --- Relay VPS (from GB10, once) ---
bash $REPO/cluster/queue-relay/deploy.sh
RELAY_TOKEN=$(ssh vps 'sudo cat /opt/queue-relay/token.txt')
curl -ks -H "Authorization: Bearer $RELAY_TOKEN" https://47.76.103.20/stats

# --- CN verifier ---
cp $REPO/cluster/queue-relay/.relay.env.example $REPO/cluster/queue-relay/.relay.env  # then edit token
bash $REPO/cluster/queue-relay/npu_drainer.sh once          # manual drain
bash $REPO/cluster/queue-relay/npu_drainer.sh start 60      # background drain loop (no crontab)

# --- GB10 generator ---
sg docker -c "docker stop qwen"                              # free memory first
cd $REPO/distill
OPUS_URL=http://127.0.0.1:8001 RELAY_URL=https://47.76.103.20 RELAY_TOKEN=$RELAY_TOKEN \
  bash geak/run_round_batch.sh problems/problems_npu_conv.jsonl results/npu_batch_r1 2 5

# --- Monitor ---
RELAY_TOKEN=$RELAY_TOKEN $PY $REPO/cluster/queue-relay/relay_client.py stats
tail -f $REPO/distill/logs/npu_batch_r1.log
```
