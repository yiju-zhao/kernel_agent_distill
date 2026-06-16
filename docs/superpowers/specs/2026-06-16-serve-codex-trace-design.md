# serve_codex Trace Backend Design

## Context

The current NPU GEAK pipeline calls `distill/opus_client.py`, which sends an
OpenAI-compatible `/v1/chat/completions` request to `distill/serve_opus.py`.
`serve_opus.py` wraps `claude -p` and streams OpenAI-style SSE chunks back to
the client. The rest of the pipeline extracts the last Python code block,
preflights it, sends it to the CN NPU sandbox through the queue relay, and
records the evaluation transcript.

Recent runs showed that generation-side empty streams can dominate the measured
pass rate. The replacement backend should preserve the existing HTTP/SSE
boundary so the evaluation path remains unchanged, while capturing a complete
Codex-side trace for every generation round.

## Goals

- Add a local `serve_codex.py` backend that exposes the same
  `/v1/chat/completions` interface expected by `opus_client.py`.
- Use `codex exec --json` as the first implementation because it emits a raw
  JSONL event stream suitable for audit and debugging.
- Persist a trace bundle per problem round, linked from the GEAK transcript.
- Preserve partial output when Codex terminates, times out, or loses the stream
  after producing usable text.
- Keep the first implementation narrow: no account pooling, dashboard, billing,
  or provider abstraction beyond the existing OpenAI-compatible boundary.

## Non-Goals

- Replacing the CN sandbox, queue relay, preflight checks, or verdict classifier.
- Rewriting `geak_loop.py` around a new SDK client.
- Storing secrets, access tokens, or unredacted environment variables in traces.
- Implementing multi-account scheduling. A self-hosted `codex2api` can still be
  tested separately through the same OpenAI-compatible URL.

## Architecture

`serve_codex.py` will be a small FastAPI service, parallel to
`serve_opus.py`.

```text
geak/run_set.py
  -> opus_client.ask_opus()
  -> http://127.0.0.1:<CODEX_PORT>/v1/chat/completions
  -> distill/serve_codex.py
  -> codex exec --json --ephemeral ...
  -> OpenAI-compatible SSE chunks
  -> extract_last_code_block()
  -> preflight + remote NPU eval
```

The GEAK code will continue to treat the generation backend as an
OpenAI-compatible chat completion service. The immediate implementation keeps
`opus_client.py` as the client module name to avoid broad churn; a later cleanup
can rename it to `gen_client.py` after the Codex backend is stable.

## Request Contract

`serve_codex.py` will implement:

- `GET /health`: returns a small JSON health response and, optionally, whether
  the `codex` executable is discoverable.
- `POST /v1/chat/completions`: accepts the existing OpenAI-style request shape:
  `model`, `messages`, `stream`, and optional backend metadata.

The service will accept optional metadata in either a top-level `metadata`
object or request headers:

- `trace_id`
- `problem_name`
- `round`
- `phase`
- `out_dir`

If metadata is missing, the service will generate a UUID-based trace id and
write under a default trace root.

## Codex Invocation

The first implementation will run one isolated Codex process per request:

```bash
codex exec --json --ephemeral \
  --sandbox read-only \
  --ask-for-approval never \
  --skip-git-repo-check \
  --model "$CODEX_MODEL" \
  "$PROMPT"
```

Important defaults:

- `CODEX_BIN`: defaults to `codex`.
- `CODEX_MODEL`: defaults from request `model`, then environment.
- `CODEX_CWD`: defaults to a scratch directory so the agent cannot edit the
  experiment repo during generation.
- `CODEX_TIMEOUT`: hard process timeout.
- `CODEX_IDLE_TIMEOUT`: optional timeout for no stdout/stderr activity.
- `CODEX_EXTRA_ARGS`: optional explicit escape hatch for local experiments.

The prompt will be produced from the OpenAI-style messages using the same
simple role-prefix strategy used by `claude-code-server.py`:

```text
System: ...

Human: ...

Assistant: ...
```

This preserves the existing GEAK conversation loop semantics.

## Trace Bundle

Each generation request will write a directory like:

```text
distill/results/<OUT_NAME>/codex_traces/<problem_name>/round_<round>_<trace_id>/
```

Files:

- `request.json`: redacted request body and metadata.
- `prompt.txt`: exact prompt sent to `codex exec`.
- `command.json`: executable path, args, cwd, selected environment keys, with
  secret values redacted.
- `codex_events.jsonl`: raw stdout JSONL events from `codex exec --json`.
- `stderr.log`: raw stderr from the Codex process.
- `sse_events.jsonl`: SSE chunks emitted by `serve_codex.py`.
- `response.txt`: accumulated final assistant text used by the client.
- `usage.json`: best-effort usage fields from `turn.completed` or related
  events.
- `timing.json`: start time, first event time, first content time, end time,
  duration, and timeout markers.
- `status.json`: return code, success flag, finish reason, salvage flag, and
  error string if any.

The GEAK round record will store `generation_trace_id` and
`generation_trace_dir` so each preflight/eval verdict can be traced back to the
exact model event stream.

## Streaming Semantics

`serve_codex.py` will translate Codex JSONL events into OpenAI-style SSE:

- Agent text deltas or completed agent messages become
  `choices[0].delta.content`.
- Reasoning events, when surfaced by Codex, are stored in `codex_events.jsonl`.
  They will not be exposed as chain-of-thought in the OpenAI-compatible stream.
- Keepalive pings are sent periodically while the Codex process is alive.
- If Codex exits cleanly, emit a final `finish_reason: stop` and `[DONE]`.
- If Codex fails after producing text, return the accumulated text and mark the
  trace as salvaged.
- If Codex fails without producing any usable text, return an HTTP 500 or an SSE
  error-equivalent path that causes `opus_client.py` to record `ask_error`.

The existing client-side salvage behavior remains a second layer of protection.

## Error Handling

Errors are classified at the generation layer before GEAK verdicts:

- `codex_not_found`
- `codex_exit_nonzero`
- `codex_timeout`
- `codex_idle_timeout`
- `codex_json_parse_error`
- `no_response_content`

These categories are written to `status.json`. GEAK still records generation
failures as `ask_error`, with the trace id attached for root-cause analysis.

## Script Integration

The NPU run script will gain a backend switch without changing the default
Claude path:

```bash
GEN_BACKEND=codex
CODEX_PORT=8002
CODEX_MODEL=gpt-5.4
RESTART_CODEX=1
```

When `GEN_BACKEND=codex`, the script starts or reuses `serve_codex.py`, sets:

```bash
OPUS_URL=http://127.0.0.1:${CODEX_PORT}
OPUS_MODEL=${CODEX_MODEL}
GEN_TRACE_ROOT=${EXP}/${OUT_DIR}/codex_traces
```

and then launches `geak/run_set.py` unchanged except for passing trace metadata
through `ask_fn`.

## Testing

Unit tests:

- Message-to-prompt conversion preserves system/user/assistant order.
- Codex JSONL parser extracts final assistant text from representative events.
- SSE conversion emits valid OpenAI-compatible chunks and `[DONE]`.
- Trace files are written with redacted sensitive keys.
- Failure cases write `status.json` and preserve partial response text.

Integration smoke tests:

- Start `serve_codex.py`, call `/health`.
- Send a trivial request through `opus_client.py` and extract a Python code
  block.
- Run `LIMIT=1 GEN_BACKEND=codex` against the remote NPU backend and confirm:
  transcript exists, trace bundle exists, code was extracted, and relay queues
  drain.

## Rollout

1. Implement `serve_codex.py` and parser tests using fixture JSONL streams.
2. Add optional trace metadata support to `opus_client.py` and `geak_loop.py`.
3. Add `GEN_BACKEND=codex` to the NPU run script.
4. Run local smoke tests.
5. Run a one-problem remote NPU smoke.
6. Run a 10-problem comparison experiment and analyze pass rate, ask-error rate,
   failure categories, latency, and token usage against the Claude backend.

## Risks

- `codex exec --json` event shapes may change across CLI releases. Tests should
  tolerate unknown event types and keep raw JSONL as the source of truth.
- Running one Codex process per generation may be slower than a persistent SDK
  or app-server connection. This is acceptable for the first trace-focused
  implementation.
- A read-only Codex sandbox should be used by default because generation should
  return text, not edit the repo.
- Trace storage can grow quickly. Cleanup policy is intentionally deferred until
  after the first comparison run, so no useful debug data is lost.
