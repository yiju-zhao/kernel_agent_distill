# Relay Streaming Dequeue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a long-lived HTTPS streaming dequeue path so the China NPU worker can wait for kernels without repeated outbound polling.

**Architecture:** The relay gains an additive `POST /stream_dequeue` endpoint that responds with newline-delimited JSON over HTTP/1.1 chunked transfer. The Python relay client gains a `stream_dequeue()` generator, and the China worker gains `RELAY_STREAM=1` mode that reads heartbeat/item events from one long-lived connection while returning results through the existing `result_queue` enqueue path.

**Tech Stack:** Python stdlib only (`http.server`, `ssl`, `json`, `urllib.request`, `threading`, `sqlite3`), pytest tests already present in the repo.

---

## File Structure

- Modify `cluster/queue-relay/shim.py`: add stream heartbeat config, chunked NDJSON response helpers, and `POST /stream_dequeue`.
- Modify `cluster/queue-relay/relay_client.py`: add a stdlib generator method `Relay.stream_dequeue(queue)` plus CLI smoke command.
- Modify `sandbox/npu-kernelgym/npu_verify_worker.py`: add stream-mode control flow while keeping current long-poll fallback.
- Modify `cluster/queue-relay/tests/test_shim_server.py`: extend existing relay server unit tests. This file is currently untracked but already matches the local testing style.
- Create `cluster/queue-relay/tests/test_relay_client.py`: unit test client stream parsing with a fake opener.
- Modify `sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py`: add stream-mode worker tests beside existing worker tests.

The torchtriton NPU tree has a duplicate worker. Keep this implementation scoped to `sandbox/npu-kernelgym/npu_verify_worker.py`, which is the path used in the reported command. Port the same worker changes to `sandbox/npu-kernelgym-torchtriton/npu_verify_worker.py` only if that tree becomes the active China verifier.

---

### Task 1: Relay Stream Endpoint

**Files:**
- Modify: `cluster/queue-relay/shim.py`
- Modify: `cluster/queue-relay/tests/test_shim_server.py`

- [ ] **Step 1: Write failing tests for chunked stream helpers and request routing**

Add these imports and tests to `cluster/queue-relay/tests/test_shim_server.py`:

```python
import json
import threading
```

```python
class BrokenPipeBuffer(io.BytesIO):
    def write(self, data):
        raise BrokenPipeError("client disconnected")


def test_stream_event_writes_chunked_ndjson_line():
    shim = load_shim()
    handler = shim.H.__new__(shim.H)
    handler.wfile = io.BytesIO()

    handler._write_stream_event({"type": "heartbeat", "ts": 1.25})

    raw = handler.wfile.getvalue()
    size, payload, trailer = raw.split(b"\r\n", 2)
    assert int(size, 16) == len(payload)
    assert json.loads(payload.decode()) == {"type": "heartbeat", "ts": 1.25}
    assert payload.endswith(b"\n")
    assert trailer == b""


def test_stream_headers_use_chunked_ndjson():
    shim = load_shim()
    handler = shim.H.__new__(shim.H)
    headers = {}
    handler.wfile = io.BytesIO()
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: headers.setdefault(key, value)
    handler.end_headers = lambda: None

    handler._send_stream_headers()

    assert handler.code == 200
    assert headers["Content-Type"] == "application/x-ndjson"
    assert headers["Transfer-Encoding"] == "chunked"
    assert headers["Connection"] == "keep-alive"
    assert handler.close_connection is True


def test_stream_event_disconnect_returns_false():
    shim = load_shim()
    handler = shim.H.__new__(shim.H)
    handler.wfile = BrokenPipeBuffer()

    assert handler._write_stream_event({"type": "heartbeat"}) is False


def test_stream_dequeue_emits_existing_item_and_removes_it(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "STREAM_HEARTBEAT", 0.001)
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    shim._db().close()
    shim.enqueue("code_queue", {"task_id": "T-stream"})

    handler = shim.H.__new__(shim.H)
    handler.wfile = io.BytesIO()
    handler.close_connection = False
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: None
    handler.end_headers = lambda: None

    events = []

    def fake_write(event):
        events.append(event)
        return len(events) < 2

    handler._write_stream_event = fake_write

    handler._stream_dequeue("code_queue")

    assert events[0] == {"type": "item", "item": {"task_id": "T-stream"}}
    assert events[1]["type"] == "heartbeat"
    assert shim.qlen("code_queue") == 0


def test_stream_dequeue_emits_heartbeat_when_empty(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    monkeypatch.setattr(shim, "STREAM_HEARTBEAT", 0.001)
    shim._db().close()

    handler = shim.H.__new__(shim.H)
    handler.wfile = io.BytesIO()
    handler.close_connection = False
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: None
    handler.end_headers = lambda: None

    calls = {"n": 0}

    def fake_write(event):
        calls["n"] += 1
        return calls["n"] < 2

    handler._write_stream_event = fake_write

    handler._stream_dequeue("code_queue")

    assert calls["n"] == 2
```

- [ ] **Step 2: Run relay tests and verify they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest cluster/queue-relay/tests/test_shim_server.py -q
```

Expected: failures mentioning missing `_write_stream_event`, `_send_stream_headers`, or `_stream_dequeue`.

- [ ] **Step 3: Implement chunked NDJSON stream support in `shim.py`**

Add this constant after `LISTEN_BACKLOG`:

```python
STREAM_HEARTBEAT = float(os.environ.get("RELAY_STREAM_HEARTBEAT", "20"))
```

Add these methods to class `H`, directly after `_send()`:

```python
    def _send_stream_headers(self):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

    def _write_stream_event(self, obj):
        payload = (json.dumps(obj) + "\n").encode()
        chunk = ("%x\r\n" % len(payload)).encode() + payload + b"\r\n"
        try:
            self.wfile.write(chunk)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
            return False

    def _stream_dequeue(self, qname):
        self._send_stream_headers()
        while True:
            with _cv:
                item = _dequeue_unlocked(qname)
                if item is None:
                    _cv.wait(timeout=STREAM_HEARTBEAT)
                    item = _dequeue_unlocked(qname)
                if item is None:
                    event = {"type": "heartbeat", "ts": time.time()}
                else:
                    event = {"type": "item", "item": item}
            if not self._write_stream_event(event):
                return
```

Update `do_POST()` after the `/dequeue` branch:

```python
        if self.path == "/stream_dequeue":
            return self._stream_dequeue(q)
```

- [ ] **Step 4: Run relay tests and verify they pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest cluster/queue-relay/tests/test_shim_server.py -q
```

Expected: all tests in `test_shim_server.py` pass.

---

### Task 2: Relay Client Stream Reader

**Files:**
- Modify: `cluster/queue-relay/relay_client.py`
- Create: `cluster/queue-relay/tests/test_relay_client.py`

- [ ] **Step 1: Write failing tests for stream parsing**

Create `cluster/queue-relay/tests/test_relay_client.py`:

```python
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relay_client import Relay


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self.lines)


class FakeOpener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, req, timeout):
        self.requests.append((req, timeout))
        return self.response


def test_stream_dequeue_yields_json_events():
    response = FakeResponse([
        b'{"type":"heartbeat","ts":1.0}\n',
        b"\n",
        b'{"type":"item","item":{"task_id":"T1"}}\n',
    ])
    opener = FakeOpener(response)
    relay = Relay("https://relay.example", "tok")
    relay._op = opener

    events = list(relay.stream_dequeue("code_queue"))

    assert events == [
        {"type": "heartbeat", "ts": 1.0},
        {"type": "item", "item": {"task_id": "T1"}},
    ]
    req, timeout = opener.requests[0]
    assert req.full_url == "https://relay.example/stream_dequeue"
    assert req.get_method() == "POST"
    assert json.loads(req.data.decode()) == {"queue": "code_queue"}
    assert req.headers["Authorization"] == "Bearer tok"
    assert timeout == relay.timeout
```

- [ ] **Step 2: Run client test and verify it fails**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest cluster/queue-relay/tests/test_relay_client.py -q
```

Expected: failure mentioning `Relay` has no attribute `stream_dequeue`.

- [ ] **Step 3: Implement `Relay.stream_dequeue()` and CLI command**

Add this method to `Relay` after `dequeue()`:

```python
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
```

Update `_cli()` usage handling:

```python
    elif cmd == "stream-dequeue":
        q = sys.argv[2] if len(sys.argv) > 2 else "code_queue"
        for event in r.stream_dequeue(q):
            print(json.dumps(event), flush=True)
```

Update the usage string to:

```python
        print("usage: relay_client.py {health|stats|enqueue Q JSON|dequeue Q [WAIT]|stream-dequeue [Q]}", file=sys.stderr)
```

- [ ] **Step 4: Run client and relay tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest cluster/queue-relay/tests/test_relay_client.py cluster/queue-relay/tests/test_shim_server.py -q
```

Expected: all selected tests pass.

---

### Task 3: China Worker Stream Mode

**Files:**
- Modify: `sandbox/npu-kernelgym/npu_verify_worker.py`
- Modify: `sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py`

- [ ] **Step 1: Write failing worker stream tests**

Add these tests to `sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py`:

```python
def test_env_flag_true_values(monkeypatch):
    monkeypatch.setenv("RELAY_STREAM", "1")
    assert w._env_flag("RELAY_STREAM") is True
    monkeypatch.setenv("RELAY_STREAM", "true")
    assert w._env_flag("RELAY_STREAM") is True
    monkeypatch.setenv("RELAY_STREAM", "yes")
    assert w._env_flag("RELAY_STREAM") is True


def test_env_flag_false_values(monkeypatch):
    monkeypatch.delenv("RELAY_STREAM", raising=False)
    assert w._env_flag("RELAY_STREAM") is False
    monkeypatch.setenv("RELAY_STREAM", "0")
    assert w._env_flag("RELAY_STREAM") is False
    monkeypatch.setenv("RELAY_STREAM", "false")
    assert w._env_flag("RELAY_STREAM") is False


def test_handle_stream_event_ignores_heartbeat():
    calls = []
    handled = w.handle_stream_event(
        FakeRelay(),
        {"type": "heartbeat", "ts": 1.0},
        process_one_fn=lambda relay, task: calls.append(task),
    )
    assert handled is False
    assert calls == []


def test_handle_stream_event_processes_item():
    calls = []
    task = {"task_id": "T-stream"}
    handled = w.handle_stream_event(
        FakeRelay(),
        {"type": "item", "item": task},
        process_one_fn=lambda relay, task: calls.append(task),
    )
    assert handled is True
    assert calls == [task]


def test_run_stream_consumes_events():
    class StreamRelay(FakeRelay):
        def stream_dequeue(self, q):
            assert q == "code_queue"
            yield {"type": "heartbeat", "ts": 1.0}
            yield {"type": "item", "item": {"task_id": "T1"}}

    calls = []
    w.run_stream(
        StreamRelay(),
        process_one_fn=lambda relay, task: calls.append(task["task_id"]),
    )

    assert calls == ["T1"]
```

- [ ] **Step 2: Run worker tests and verify they fail**

Run:

```bash
PYTHONPATH=sandbox/npu-kernelgym /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py -q
```

Expected: failures mentioning missing `_env_flag`, `handle_stream_event`, or `run_stream`.

- [ ] **Step 3: Implement stream-mode helpers**

Add this constant after `RELAY_DEQUEUE_WAIT`:

```python
RELAY_STREAM_RETRY = float(os.environ.get("RELAY_STREAM_RETRY", "5"))
```

Add these functions before `main()`:

```python
def _env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def handle_stream_event(relay, event, process_one_fn=process_one):
    if event.get("type") == "heartbeat":
        return False
    if event.get("type") != "item":
        raise ValueError(f"unknown stream event type: {event.get('type')!r}")
    task = event.get("item")
    if not isinstance(task, dict):
        raise ValueError("stream item event missing object item")
    process_one_fn(relay, task)
    return True


def run_stream(relay, process_one_fn=process_one):
    for event in relay.stream_dequeue("code_queue"):
        handle_stream_event(relay, event, process_one_fn=process_one_fn)


def run_poll_loop(relay):
    while True:
        try:
            task = relay.dequeue("code_queue", wait=RELAY_DEQUEUE_WAIT)
        except Exception as e:
            print(f"[npu-worker] relay error, retry in 5s: {e}", flush=True)
            time.sleep(5)
            continue
        if task is None:
            continue
        try:
            process_one(relay, task)
        except Exception as e:
            print(f"[npu-worker] could not return result for {task.get('task_id')}: {e}", flush=True)
            time.sleep(5)
```

- [ ] **Step 4: Update `main()` to select stream or poll mode**

Replace the loop inside `main()` with:

```python
    if _env_flag("RELAY_STREAM", default=False):
        print(f"[npu-worker] up; sandbox={SANDBOX_URL}; relay={os.environ['RELAY_URL']} "
              f"proxy={_redact_proxy(proxy)}; streaming code_queue "
              f"retry={RELAY_STREAM_RETRY:g}s", flush=True)
        while True:
            try:
                run_stream(relay)
            except Exception as e:
                print(f"[npu-worker] relay stream error, retry in "
                      f"{RELAY_STREAM_RETRY:g}s: {e}", flush=True)
                time.sleep(RELAY_STREAM_RETRY)
        return

    print(f"[npu-worker] up; sandbox={SANDBOX_URL}; relay={os.environ['RELAY_URL']} "
          f"proxy={_redact_proxy(proxy)}; long-polling code_queue "
          f"wait={RELAY_DEQUEUE_WAIT:g}s", flush=True)
    run_poll_loop(relay)
```

- [ ] **Step 5: Run worker tests**

Run:

```bash
PYTHONPATH=sandbox/npu-kernelgym /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py -q
```

Expected: all selected worker tests pass.

---

### Task 4: End-to-End Verification and Syntax Checks

**Files:**
- Verify: `cluster/queue-relay/shim.py`
- Verify: `cluster/queue-relay/relay_client.py`
- Verify: `sandbox/npu-kernelgym/npu_verify_worker.py`

- [ ] **Step 1: Run focused pytest suite**

Run:

```bash
PYTHONPATH=sandbox/npu-kernelgym /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest cluster/queue-relay/tests/test_shim_server.py cluster/queue-relay/tests/test_relay_client.py sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py -q
```

Expected: all selected tests pass.

- [ ] **Step 2: Run py_compile**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m py_compile cluster/queue-relay/shim.py cluster/queue-relay/relay_client.py sandbox/npu-kernelgym/npu_verify_worker.py
```

Expected: command exits with status 0 and prints no output.

- [ ] **Step 3: Review git diff**

Run:

```bash
git diff --stat -- cluster/queue-relay/shim.py cluster/queue-relay/relay_client.py cluster/queue-relay/tests/test_shim_server.py cluster/queue-relay/tests/test_relay_client.py sandbox/npu-kernelgym/npu_verify_worker.py sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py
```

Expected: diff contains only the stream dequeue implementation and tests.

- [ ] **Step 4: Manual deployment command for later China-side test**

After tests pass and the relay is deployed, run the China worker with:

```bash
RELAY_STREAM=1 \
PYTHONPATH=$REPO/cluster/queue-relay \
/home/anaconda3/bin/python3 $REPO/sandbox/npu-kernelgym/npu_verify_worker.py
```

Expected worker startup line includes `streaming code_queue`. On the VPS, `ss` should show a small number of long-lived established connections from the China proxy exit IP.
