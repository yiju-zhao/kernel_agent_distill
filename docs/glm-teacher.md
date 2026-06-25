# GLM-5.2 as the teacher (branch: `glm`)

Swap the teacher from Opus to **GLM-5.2** while keeping the entire GEAK harness,
eval sandboxes, relay, reflector, and templates unchanged.

## Why this is a config swap, not a rewrite

The teacher plugs into the harness through one injected function,
`ask_fn(messages) -> (text, _)` (`distill/geak/geak_loop.py:181`). In production it is
wired as `opus_client.ask_opus` → the OpenAI-compatible proxy on `:8001`
(`serving/claude-code-server.py`), which shells out to the **Claude Code CLI**:

```
claude -p --effort <OPUS_EFFORT> --output-format stream-json --model <req.model> ...
```

Two facts make the swap trivial:

1. **The model is request-driven.** `OPUS_MODEL` (set on the `run_set.py` /
   `run_round_batch.py` side) travels in the request body and becomes
   `claude --model <m>` (`serving/claude-code-server.py:78`). Set `OPUS_MODEL=glm-5.2`.
2. **The provider is env-driven.** `claude` honors `ANTHROPIC_BASE_URL` /
   `ANTHROPIC_AUTH_TOKEN` from the proxy's environment. z.ai exposes an
   **Anthropic-API-compatible endpoint** (`https://api.z.ai/api/anthropic`) — GLM-5.2
   is a documented drop-in for Claude Code ("keep the same CLI; swap the provider").

The `stream-json` events the proxy parses are emitted by **Claude Code itself**, not
the provider, so the proxy's content/thinking parsing and `opus_client.py`'s salvage
logic keep working as long as the endpoint returns valid Anthropic-format responses.
Effort even maps 1:1 (`low|medium|high|xhigh|max`).

**Net code change to the loop: none.** Only configuration + an optional launcher.

### Why not zcode itself?
`zcode` is z.ai's **desktop GUI app** (Electron, ~v3.1.6). It has no documented CLI /
headless / print / batch mode and cannot be driven unattended, so it cannot sit inside
an automated loop. The faithful "agentic harness + GLM" path is therefore **Claude Code
pointed at GLM**, which preserves real tool-use (the execute-and-measure behavior that
made the Opus teacher strong). OpenCode + z.ai's OpenAI endpoint
(`https://api.z.ai/api/coding/paas/v4`) is an alternative non-Claude-Code agent, not
pursued here.

## Setup

```bash
cp serving/glm.env.example serving/glm.env     # glm.env is gitignored (*.env)
$EDITOR serving/glm.env                         # set ANTHROPIC_AUTH_TOKEN, pick OPUS_EFFORT

# Start the proxy wired to GLM (foreground; backgrounding pattern below)
bash serving/serve_glm.sh
```

Background launch, matching the documented Opus pattern (run from a throwaway CWD):

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
source serving/glm.env
cd /tmp/glm_server_scratch && env -u CLAUDE_EFFORT \
  OPUS_HOST=127.0.0.1 OPUS_PORT=8001 OPUS_EFFORT="$OPUS_EFFORT" \
  ANTHROPIC_BASE_URL="$ANTHROPIC_BASE_URL" ANTHROPIC_AUTH_TOKEN="$ANTHROPIC_AUTH_TOKEN" \
  API_TIMEOUT_MS="$API_TIMEOUT_MS" \
  setsid nohup "$PY" <repo>/distill/serve_opus.py >> serve_glm.log 2>&1 & disown
```

Run a probe (note `OPUS_MODEL=glm-5.2`):

```bash
EXP=<repo>/distill
OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=glm-5.2 setsid nohup "$PY" $EXP/geak/run_set.py \
  --problems $EXP/problems/problems_conv_probe.jsonl --limit 4 --out-dir results/glm_conv_probe \
  >> $EXP/logs/glm_conv_probe.log 2>&1 & disown
```

## Smoke test FIRST (the one real gate)

Before any full run, confirm GLM answers headlessly through `claude -p` with the proxy.
This is the only step that can actually fail the approach.

```bash
# 1. proxy is up
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"glm-5.2","stream":true,"messages":[{"role":"user","content":"Reply with only a python code block that prints hi."}]}'

# 2. the harness-side path (Gate B in opus_client.py:111 reads OPUS_URL/OPUS_MODEL)
OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=glm-5.2 "$PY" distill/opus_client.py
```

Expect a fenced code block back. Then run **one** conv problem before the full set.

## Verification checklist (GLM-specific risks)

These are behavior differences to confirm, not integration bugs:

- [ ] **Provider actually used, not your Anthropic account.** Claude Code may prefer an
      OAuth login / `ANTHROPIC_API_KEY` over `ANTHROPIC_AUTH_TOKEN`. `glm.env` does
      `unset ANTHROPIC_API_KEY`; also confirm the proxy process isn't inheriting a
      Claude OAuth session (check the first response really came from GLM).
- [ ] **`--effort` reaches GLM as a thinking budget.** The proxy passes `--effort`
      (`serving/claude-code-server.py:74`); confirm GLM honors it (not just a no-op).
- [ ] **Tool use + auto-approve in `-p` mode.** The teacher must run Bash benchmarks
      unattended. Confirm GLM-via-Claude-Code actually executes tools headlessly and
      doesn't stall on a permission prompt.
- [ ] **Thinking blocks.** If GLM's endpoint doesn't emit Anthropic `thinking` blocks,
      you simply get no `thinking_delta` — harmless (the loop ignores it,
      `geak_loop.py:181`), but the keepalive cadence may differ; watch for false
      inactivity timeouts (`opus_client.py` `inactivity_timeout`).
- [ ] **Model id.** `glm-5.2`; use `glm-5.2[1m]` for 1M context.
- [ ] **Long-run stability.** xhigh rounds are slow; `opus_client` uses
      `hard_cap=3600`, `retries=0`. Adjust if GLM's latency profile differs.

## Expect a prompt re-tuning + re-baseline pass

The system prompt and reflector hints were tuned to Opus's failure modes (e.g. the
"Wall-A torch relapse"). GLM will fail differently. Plan to:

1. Re-run `results/glm_conv_probe` and compare strict-pass vs the Opus baseline
   (`distill/results/geak_conv_probe_xhigh/`, 4/4).
2. Iterate the system prompt (`distill/geak/run_set.py:19`) / reflector
   (`distill/geak/reflector.py`) if GLM relapses to torch or trips the AST gate
   differently.

This is iteration cost, not integration cost — the harness contract is unchanged.
