# Relay Streaming Dequeue Design

## Context

The China-side NPU verifier currently waits for work by calling
`Relay.dequeue("code_queue", wait=25)`. When the queue is empty, the relay holds
that HTTPS request open until a task arrives or the wait window expires. The
Huawei egress gateway appears to close these idle long-poll requests before the
relay responds, which produces worker errors such as:

```text
Remote end closed connection without response
```

We want the China side to avoid frequent outbound polling while still starting
the sandbox promptly when a new kernel arrives.

## Goal

Add a single long-lived HTTPS connection from the China worker to the relay. The
relay streams queue events over that connection. When a task arrives, the worker
receives it immediately, runs the local sandbox, returns the result with the
existing `enqueue("result_queue", ...)` path, and then keeps waiting on the same
stream.

## Non-Goals

- No inbound connection to the China server.
- No WebSocket or raw tunnel transport.
- No change to the existing queue durability model.
- No change to the result queue protocol.
- No batching requirement for the generator side.

## Architecture

Add a new relay endpoint:

```text
POST /stream_dequeue
```

Request body:

```json
{"queue":"code_queue"}
```

Response:

- HTTP/1.1 `200 OK`
- `Content-Type: application/x-ndjson`
- `Transfer-Encoding: chunked`
- one newline-delimited JSON event per line

Event shapes:

```json
{"type":"heartbeat","ts":1710000000.0}
{"type":"item","item":{...}}
```

The endpoint uses the same bearer token auth and queue whitelist as the current
`/dequeue` endpoint. It checks the SQLite FIFO under the same condition variable
used by `enqueue()`. If no task is available, it sends a heartbeat every
`RELAY_STREAM_HEARTBEAT` seconds, defaulting to 20 seconds. Heartbeats keep the
corporate HTTPS path active without creating new HTTP requests.

## Worker Flow

The China worker gains a stream mode controlled by:

```text
RELAY_STREAM=1
```

In stream mode:

1. Open `POST /stream_dequeue` through the existing proxy.
2. Read NDJSON events from the response body.
3. Ignore heartbeat events.
4. For each item event, run `process_one(relay, task)` synchronously.
5. Return results with the existing `relay.enqueue("result_queue", ...)`.
6. If the stream breaks, log the relay error, sleep 5 seconds, and reconnect.

The current long-poll loop remains available as fallback when `RELAY_STREAM=0`.
This keeps the change deployable in stages: update the VPS relay first, then
enable stream mode on the China worker.

## Error Handling

- If the client disconnects, the relay stream handler exits without treating it
  as a service failure.
- If JSON parsing fails on the worker stream, the worker logs the error and
  reconnects.
- If sandbox execution fails, `process_one()` keeps the current behavior: it
  returns a synthetic failed verdict to `result_queue`.
- If result enqueue fails after a task was processed, the current behavior
  remains: the worker logs the failure, sleeps, and the GB10 side eventually
  times out.
- Heartbeat write failure is treated as stream disconnect.

## Compatibility

Existing clients continue using:

```text
GET /health
GET /stats
POST /enqueue
POST /dequeue
```

No existing endpoint changes behavior. The new endpoint is additive.

## Testing

Unit tests cover:

- relay stream emits heartbeat events when the queue is empty;
- relay stream emits an item event after enqueue notification;
- relay stream exits cleanly when the client disconnects;
- worker stream mode consumes an item and calls `process_one()`;
- worker falls back to the existing poll loop when `RELAY_STREAM=0`.

Manual deployment verification:

1. Deploy the updated relay to the VPS.
2. Start the China worker with `RELAY_STREAM=1`.
3. Confirm worker startup logs mention streaming mode.
4. Check the VPS with `ss` and confirm a small number of long-lived established
   connections from the China proxy exit IP instead of repeated short polling
   connections.
5. Enqueue a test kernel and confirm the worker runs the sandbox and returns a
   result through `result_queue`.

## Rollout

1. Add and test `/stream_dequeue` locally.
2. Add worker stream mode while keeping long-poll fallback.
3. Deploy relay.
4. Run one China worker with `RELAY_STREAM=1`.
5. If the gateway rejects chunked streaming, disable stream mode with
   `RELAY_STREAM=0` and continue using the existing path while investigating
   heartbeat timing.
