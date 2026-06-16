# serve_codex Trace Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Codex generation backend that preserves the current OpenAI-compatible chat/SSE interface while saving a complete per-round Codex JSONL trace bundle.

**Architecture:** Add `distill/serve_codex.py` as a FastAPI service parallel to `serve_opus.py`. It converts chat messages into a single prompt, runs `codex exec --json`, translates Codex event output into OpenAI-compatible SSE chunks, and writes a trace directory for each generation request. GEAK passes deterministic trace metadata per problem round but otherwise keeps the existing extraction, preflight, relay, and CN sandbox path unchanged.

**Tech Stack:** Python 3.10, FastAPI, uvicorn, asyncio subprocesses, pytest, existing `distill/opus_client.py`, existing GEAK tests under `distill/geak/tests`.

---

## File Structure

- Create `distill/serve_codex.py`: FastAPI app, request models, prompt conversion, trace writer, Codex JSONL parsing, SSE conversion, subprocess runner, health endpoint.
- Create `distill/geak/tests/test_serve_codex.py`: pure helper tests plus fake-process tests for trace files and SSE output.
- Modify `distill/opus_client.py`: add optional `metadata` to the OpenAI-compatible request body and preserve current behavior when metadata is absent.
- Modify `distill/geak/geak_loop.py`: generate trace metadata per ask call, pass it to ask functions that accept metadata, and record trace fields in each round record.
- Modify `distill/geak/run_set.py`: pass metadata through `ask_fn` to `ask_opus`.
- Modify `distill/geak/run_npu_conv10_xhigh.sh`: add `GEN_BACKEND=codex` startup path for `serve_codex.py`, while leaving the current Claude/Opus path as the default.
- Modify or add tests in `distill/geak/tests/test_geak_loop.py` and `distill/geak/tests/test_run_set_eval_backend.py` only where the existing tests need coverage for metadata forwarding.

## Task 1: Add Pure Codex Server Helpers

**Files:**
- Create: `distill/serve_codex.py`
- Create: `distill/geak/tests/test_serve_codex.py`

- [ ] **Step 1: Write failing tests for prompt conversion, path sanitization, and redaction**

Add this initial test file:

```python
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve_codex import messages_to_prompt, redact_secrets, sanitize_component


def test_messages_to_prompt_preserves_role_order():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "previous"},
        {"role": "tool", "content": "tool text"},
    ]
    assert messages_to_prompt(messages) == (
        "System: sys\n\n"
        "Human: hello\n\n"
        "Assistant: previous\n\n"
        "tool: tool text"
    )


def test_sanitize_component_keeps_trace_paths_local():
    assert sanitize_component("1203/../../x") == "1203_.._.._x"
    assert sanitize_component("") == "unknown"
    assert sanitize_component(None) == "unknown"


def test_redact_secrets_recurses_dicts_and_lists():
    raw = {
        "authorization": "Bearer abc",
        "nested": [{"RELAY_TOKEN": "secret"}, {"safe": "value"}],
        "api_key": "sk-test",
    }
    redacted = redact_secrets(raw)
    assert redacted["authorization"] == "<redacted>"
    assert redacted["nested"][0]["RELAY_TOKEN"] == "<redacted>"
    assert redacted["nested"][1]["safe"] == "value"
    assert redacted["api_key"] == "<redacted>"
```

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: fails with `ModuleNotFoundError: No module named 'serve_codex'`.

- [ ] **Step 3: Implement minimal pure helpers**

Create `distill/serve_codex.py` with these imports and helpers:

```python
#!/usr/bin/env python3
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel


SECRET_KEY_RE = re.compile(r"(token|secret|password|authorization|cookie|api[_-]?key|auth)", re.I)


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "gpt-5.4"
    messages: List[Message]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    stream: bool = False
    metadata: Optional[Dict[str, Any]] = None


def messages_to_prompt(messages: Iterable[Dict[str, str] | Message]) -> str:
    parts = []
    for msg in messages:
        role = msg.role if isinstance(msg, Message) else msg.get("role", "")
        content = msg.content if isinstance(msg, Message) else msg.get("content", "")
        if role == "system":
            label = "System"
        elif role == "user":
            label = "Human"
        elif role == "assistant":
            label = "Assistant"
        else:
            label = role or "message"
        parts.append(f"{label}: {content}")
    return "\n\n".join(parts)


def sanitize_component(value: Any, default: str = "unknown") -> str:
    text = str(value).strip() if value is not None else ""
    if not text:
        return default
    text = text.replace(os.sep, "_")
    if os.altsep:
        text = text.replace(os.altsep, "_")
    text = re.sub(r"[^A-Za-z0-9_.=-]+", "_", text)
    return text.strip("._") or default


def redact_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if SECRET_KEY_RE.search(str(key)):
                out[key] = "<redacted>"
            else:
                out[key] = redact_secrets(item)
        return out
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value


app = FastAPI()
```

- [ ] **Step 4: Run helper tests and confirm they pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
git add distill/serve_codex.py distill/geak/tests/test_serve_codex.py
git commit -m "Add Codex server helper tests"
```

## Task 2: Add Trace Context and Codex Event Parsing

**Files:**
- Modify: `distill/serve_codex.py`
- Modify: `distill/geak/tests/test_serve_codex.py`

- [ ] **Step 1: Write failing tests for trace paths and event parsing**

Append these tests:

```python
from pathlib import Path

from serve_codex import (
    build_trace_context,
    extract_text_from_event,
    extract_usage_from_event,
)


def test_build_trace_context_uses_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("GEN_TRACE_ROOT", str(tmp_path / "traces"))
    ctx = build_trace_context({
        "problem_name": "1203",
        "round": 2,
        "phase": "correct",
        "trace_id": "1203_correct_r2_abcd1234",
    })
    assert ctx["trace_id"] == "1203_correct_r2_abcd1234"
    assert ctx["problem_name"] == "1203"
    assert ctx["round"] == "2"
    assert ctx["phase"] == "correct"
    assert Path(ctx["trace_dir"]).name == "round_2_1203_correct_r2_abcd1234"
    assert Path(ctx["trace_dir"]).parent.name == "1203"


def test_extract_text_from_codex_completed_agent_message():
    event = {
        "type": "item.completed",
        "item": {"type": "agent_message", "text": "```python\nprint('hi')\n```"},
    }
    assert extract_text_from_event(event) == "```python\nprint('hi')\n```"


def test_extract_text_from_codex_delta_shapes():
    assert extract_text_from_event({
        "type": "item.agent_message.delta",
        "delta": "abc",
    }) == "abc"
    assert extract_text_from_event({
        "type": "item/agentMessage/delta",
        "params": {"delta": {"text": "xyz"}},
    }) == "xyz"


def test_extract_usage_from_turn_completed():
    event = {
        "type": "turn.completed",
        "usage": {
            "input_tokens": 10,
            "cached_input_tokens": 4,
            "output_tokens": 7,
            "reasoning_output_tokens": 3,
        },
    }
    assert extract_usage_from_event(event)["output_tokens"] == 7
```

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: fails with missing imports such as `build_trace_context`.

- [ ] **Step 3: Implement trace context and event parser helpers**

Add these helpers to `distill/serve_codex.py` after `redact_secrets`:

```python
def build_trace_context(metadata: Optional[Dict[str, Any]]) -> Dict[str, str]:
    meta = metadata or {}
    trace_root = meta.get("trace_root") or os.environ.get("GEN_TRACE_ROOT") or "/tmp/serve_codex_traces"
    problem_name = sanitize_component(meta.get("problem_name"))
    round_value = sanitize_component(meta.get("round"), default="0")
    phase = sanitize_component(meta.get("phase"), default="generation")
    trace_id = sanitize_component(meta.get("trace_id"), default=f"{problem_name}_{phase}_r{round_value}_{uuid.uuid4().hex[:8]}")
    trace_dir = Path(trace_root) / problem_name / f"round_{round_value}_{trace_id}"
    return {
        "trace_root": str(trace_root),
        "trace_dir": str(trace_dir),
        "trace_id": trace_id,
        "problem_name": problem_name,
        "round": round_value,
        "phase": phase,
    }


def extract_text_from_event(event: Dict[str, Any]) -> Optional[str]:
    etype = event.get("type") or event.get("method")
    item = event.get("item") or {}
    if etype == "item.completed" and item.get("type") == "agent_message":
        return item.get("text") or item.get("content")
    if etype in {"item.agent_message.delta", "item/agentMessage/delta", "item.delta"}:
        delta = event.get("delta")
        if isinstance(delta, str):
            return delta
        if isinstance(delta, dict):
            return delta.get("text") or delta.get("content")
        params_delta = ((event.get("params") or {}).get("delta") or {})
        if isinstance(params_delta, str):
            return params_delta
        if isinstance(params_delta, dict):
            return params_delta.get("text") or params_delta.get("content")
    if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
        return item["text"]
    return None


def extract_usage_from_event(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
        return event["usage"]
    params = event.get("params") or {}
    if isinstance(params.get("usage"), dict):
        return params["usage"]
    return None
```

- [ ] **Step 4: Run tests and confirm they pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: all tests in `test_serve_codex.py` pass.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add distill/serve_codex.py distill/geak/tests/test_serve_codex.py
git commit -m "Parse Codex events and trace metadata"
```

## Task 3: Add Trace Writer and SSE Conversion

**Files:**
- Modify: `distill/serve_codex.py`
- Modify: `distill/geak/tests/test_serve_codex.py`

- [ ] **Step 1: Write failing tests for trace files and SSE chunks**

Append these tests:

```python
from serve_codex import TraceWriter, sse_content, sse_done


def test_trace_writer_writes_core_bundle(tmp_path):
    ctx = {
        "trace_dir": str(tmp_path / "trace"),
        "trace_id": "tid",
        "problem_name": "p",
        "round": "0",
        "phase": "correct",
    }
    writer = TraceWriter(ctx)
    writer.write_request({"metadata": ctx, "authorization": "secret"})
    writer.write_prompt("Human: generate")
    writer.write_command({"args": ["codex", "exec"], "env": {"CODEX_ACCESS_TOKEN": "x", "SAFE": "y"}})
    writer.append_event({"type": "turn.started"})
    writer.append_stderr("stderr line\n")
    writer.append_sse("data: ping\n\n")
    writer.write_response("final")
    writer.write_usage({"output_tokens": 5})
    writer.finish(success=True, returncode=0, finish_reason="stop", salvaged=False, error=None)

    root = tmp_path / "trace"
    assert json.loads((root / "request.json").read_text())["authorization"] == "<redacted>"
    assert (root / "prompt.txt").read_text() == "Human: generate"
    assert json.loads((root / "command.json").read_text())["env"]["CODEX_ACCESS_TOKEN"] == "<redacted>"
    assert json.loads((root / "codex_events.jsonl").read_text().strip())["type"] == "turn.started"
    assert (root / "stderr.log").read_text() == "stderr line\n"
    assert (root / "response.txt").read_text() == "final"
    assert json.loads((root / "status.json").read_text())["success"] is True


def test_sse_helpers_match_openai_chunk_shape():
    chunk = sse_content("abc", model="gpt-5.4")
    assert chunk.startswith("data: ")
    body = json.loads(chunk[len("data: "):])
    assert body["choices"][0]["delta"]["content"] == "abc"
    assert sse_done() == "data: [DONE]\n\n"
```

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: fails with missing `TraceWriter` and SSE helpers.

- [ ] **Step 3: Implement trace writer and SSE helpers**

Add these classes and functions to `distill/serve_codex.py`:

```python
class TraceWriter:
    def __init__(self, context: Dict[str, str]):
        self.context = context
        self.root = Path(context["trace_dir"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.started_at = time.time()
        self.first_event_at = None
        self.first_text_at = None

    def _write_json(self, name: str, value: Any) -> None:
        (self.root / name).write_text(json.dumps(redact_secrets(value), indent=2, sort_keys=True), encoding="utf-8")

    def write_request(self, request_body: Dict[str, Any]) -> None:
        self._write_json("request.json", request_body)

    def write_prompt(self, prompt: str) -> None:
        (self.root / "prompt.txt").write_text(prompt, encoding="utf-8")

    def write_command(self, command: Dict[str, Any]) -> None:
        self._write_json("command.json", command)

    def append_event(self, event: Dict[str, Any]) -> None:
        if self.first_event_at is None:
            self.first_event_at = time.time()
        with (self.root / "codex_events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")

    def append_stderr(self, text: str) -> None:
        with (self.root / "stderr.log").open("a", encoding="utf-8") as f:
            f.write(text)

    def append_sse(self, text: str) -> None:
        with (self.root / "sse_events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "chunk": text}) + "\n")

    def mark_text(self) -> None:
        if self.first_text_at is None:
            self.first_text_at = time.time()

    def write_response(self, response: str) -> None:
        (self.root / "response.txt").write_text(response, encoding="utf-8")

    def write_usage(self, usage: Dict[str, Any]) -> None:
        self._write_json("usage.json", usage)

    def finish(self, *, success: bool, returncode: Optional[int], finish_reason: str,
               salvaged: bool, error: Optional[str]) -> None:
        ended_at = time.time()
        self._write_json("timing.json", {
            "started_at": self.started_at,
            "first_event_at": self.first_event_at,
            "first_text_at": self.first_text_at,
            "ended_at": ended_at,
            "duration_sec": ended_at - self.started_at,
        })
        self._write_json("status.json", {
            "success": success,
            "returncode": returncode,
            "finish_reason": finish_reason,
            "salvaged": salvaged,
            "error": error,
            **self.context,
        })


def sse_content(text: str, *, model: str) -> str:
    body = {
        "id": f"chatcmpl-codex-{int(time.time())}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    }
    return f"data: {json.dumps(body)}\n\n"


def sse_final(*, model: str, finish_reason: str = "stop") -> str:
    body = {
        "id": f"chatcmpl-codex-{int(time.time())}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(body)}\n\n"


def sse_done() -> str:
    return "data: [DONE]\n\n"
```

- [ ] **Step 4: Run tests and confirm they pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: all tests in `test_serve_codex.py` pass.

- [ ] **Step 5: Commit Task 3**

Run:

```bash
git add distill/serve_codex.py distill/geak/tests/test_serve_codex.py
git commit -m "Write Codex trace bundles"
```

## Task 4: Implement Codex Subprocess Streaming and FastAPI Endpoints

**Files:**
- Modify: `distill/serve_codex.py`
- Modify: `distill/geak/tests/test_serve_codex.py`

- [ ] **Step 1: Write failing tests using a fake Codex executable**

Append these tests:

```python
import stat
from fastapi.testclient import TestClient

import serve_codex


def _fake_codex(tmp_path, body_lines, stderr_text="", exit_code=0):
    exe = tmp_path / "fake_codex.py"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"lines = {body_lines!r}\n"
        "for line in lines:\n"
        "    print(line, flush=True)\n"
        f"sys.stderr.write({stderr_text!r})\n"
        f"raise SystemExit({exit_code})\n",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(exe)


def test_health_reports_codex_binary(monkeypatch, tmp_path):
    fake = _fake_codex(tmp_path, [])
    monkeypatch.setenv("CODEX_BIN", fake)
    client = TestClient(serve_codex.app)
    data = client.get("/health").json()
    assert data["ok"] is True
    assert data["codex_bin"] == fake
    assert data["codex_found"] is True


def test_chat_completion_streams_fake_codex_and_writes_trace(monkeypatch, tmp_path):
    line = json.dumps({
        "type": "item.completed",
        "item": {"type": "agent_message", "text": "```python\nprint('hi')\n```"},
    })
    fake = _fake_codex(tmp_path, [line], stderr_text="warn\n")
    monkeypatch.setenv("CODEX_BIN", fake)
    monkeypatch.setenv("GEN_TRACE_ROOT", str(tmp_path / "traces"))
    monkeypatch.setenv("CODEX_CWD", str(tmp_path))
    client = TestClient(serve_codex.app)

    with client.stream("POST", "/v1/chat/completions", json={
        "model": "gpt-5.4",
        "stream": True,
        "metadata": {
            "problem_name": "p",
            "round": 0,
            "phase": "correct",
            "trace_id": "tid",
        },
        "messages": [{"role": "user", "content": "return code"}],
    }) as response:
        text = "".join(response.iter_text())

    assert response.status_code == 200
    assert "print('hi')" in text
    assert "data: [DONE]" in text
    trace = tmp_path / "traces" / "p" / "round_0_tid"
    assert (trace / "codex_events.jsonl").exists()
    assert (trace / "stderr.log").read_text() == "warn\n"
    assert "print('hi')" in (trace / "response.txt").read_text()
    assert json.loads((trace / "status.json").read_text())["success"] is True


def test_chat_completion_returns_500_when_fake_codex_has_no_text(monkeypatch, tmp_path):
    fake = _fake_codex(tmp_path, [json.dumps({"type": "turn.started"})], exit_code=0)
    monkeypatch.setenv("CODEX_BIN", fake)
    monkeypatch.setenv("GEN_TRACE_ROOT", str(tmp_path / "traces"))
    monkeypatch.setenv("CODEX_CWD", str(tmp_path))
    client = TestClient(serve_codex.app)
    response = client.post("/v1/chat/completions", json={
        "model": "gpt-5.4",
        "stream": False,
        "metadata": {"problem_name": "p", "round": 0, "phase": "correct", "trace_id": "tid"},
        "messages": [{"role": "user", "content": "return code"}],
    })
    assert response.status_code == 500
    status = json.loads((tmp_path / "traces" / "p" / "round_0_tid" / "status.json").read_text())
    assert status["success"] is False
    assert status["finish_reason"] == "no_response_content"
```

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: fails because `/health` and `/v1/chat/completions` are not implemented.

- [ ] **Step 3: Implement command building, subprocess collection, and endpoints**

Add these functions and endpoints to `distill/serve_codex.py`:

```python
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def build_codex_command(model: str, prompt: str) -> List[str]:
    codex_bin = os.environ.get("CODEX_BIN", "codex")
    args = [
        codex_bin,
        "exec",
        "--json",
        "--ephemeral",
        "--sandbox",
        os.environ.get("CODEX_SANDBOX", "read-only"),
        "--ask-for-approval",
        "never",
        "--skip-git-repo-check",
        "--model",
        model,
    ]
    extra = os.environ.get("CODEX_EXTRA_ARGS", "").strip()
    if extra:
        args.extend(extra.split())
    args.append(prompt)
    return args


def _prepare_codex_run(req: ChatCompletionRequest, request_body: Dict[str, Any],
                       context: Dict[str, str]):
    prompt = messages_to_prompt(req.messages)
    writer = TraceWriter(context)
    writer.write_request(request_body)
    writer.write_prompt(prompt)
    model = req.model or os.environ.get("CODEX_MODEL", "gpt-5.4")
    cmd = build_codex_command(model, prompt)
    cwd = os.environ.get("CODEX_CWD", "/tmp/serve_codex_scratch")
    Path(cwd).mkdir(parents=True, exist_ok=True)
    writer.write_command({
        "args": cmd[:-1] + ["<prompt>"],
        "cwd": cwd,
        "env": {k: os.environ.get(k) for k in sorted(os.environ)
                if k.startswith("CODEX_") or k.startswith("OPENAI_")},
    })
    return prompt, writer, model, cmd, cwd


async def iter_codex_run(req: ChatCompletionRequest, request_body: Dict[str, Any],
                         context: Dict[str, str]):
    import asyncio

    _, writer, model, cmd, cwd = _prepare_codex_run(req, request_body, context)
    timeout = _env_int("CODEX_TIMEOUT", 3600)
    ping_interval = _env_int("CODEX_PING_INTERVAL", 15)
    started = time.time()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=64 * 1024 * 1024,
    )
    response_parts: List[str] = []
    usage = None
    error = None
    timed_out = False

    async def read_stderr() -> None:
        assert proc.stderr is not None
        while True:
            line = await proc.stderr.readline()
            if not line:
                break
            writer.append_stderr(line.decode("utf-8", "replace"))

    stderr_task = asyncio.create_task(read_stderr())

    try:
        assert proc.stdout is not None
        while True:
            if time.time() - started > timeout:
                timed_out = True
                error = f"codex_timeout after {timeout}s"
                proc.kill()
                break
            try:
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=ping_interval)
            except asyncio.TimeoutError:
                yield {"kind": "ping", "writer": writer}
                continue
            if not line:
                break
            raw = line.decode("utf-8", "replace").rstrip("\n")
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                event = {"type": "codex_json_parse_error", "raw": raw}
            writer.append_event(event)
            text = extract_text_from_event(event)
            if text:
                writer.mark_text()
                response_parts.append(text)
                yield {"kind": "text", "text": text, "model": model, "writer": writer}
            ev_usage = extract_usage_from_event(event)
            if ev_usage is not None:
                usage = ev_usage
        returncode = await proc.wait()
        await stderr_task
    except asyncio.TimeoutError:
        timed_out = True
        proc.kill()
        returncode = await proc.wait()
        error = f"codex_timeout after {timeout}s"

    response_text = "".join(response_parts)
    if usage is not None:
        writer.write_usage(usage)
    writer.write_response(response_text)
    success = bool(response_text.strip())
    if timed_out:
        finish_reason = "codex_timeout" if not success else "stop"
    elif returncode != 0 and not success:
        finish_reason = "codex_exit_nonzero"
        error = error or f"codex exited with {returncode}"
    elif not success:
        finish_reason = "no_response_content"
        error = error or "codex produced no assistant text"
    else:
        finish_reason = "stop"
    writer.finish(
        success=success,
        returncode=returncode,
        finish_reason=finish_reason,
        salvaged=success and returncode != 0,
        error=error,
    )
    result = {
        "text": response_text,
        "model": model,
        "success": success,
        "finish_reason": finish_reason,
        "trace": context,
        "error": error,
        "writer": writer,
    }
    yield {"kind": "final", "result": result, "writer": writer}


async def collect_codex(req: ChatCompletionRequest, request_body: Dict[str, Any],
                        context: Dict[str, str]) -> Dict[str, Any]:
    final = None
    async for item in iter_codex_run(req, request_body, context):
        if item["kind"] == "final":
            final = item["result"]
    assert final is not None
    return final


async def stream_codex_chat(req: ChatCompletionRequest, request_body: Dict[str, Any],
                            context: Dict[str, str]):
    async for item in iter_codex_run(req, request_body, context):
        writer = item["writer"]
        if item["kind"] == "ping":
            chunk = ": ping\n\n"
            writer.append_sse(chunk)
            yield chunk
        elif item["kind"] == "text":
            chunk = sse_content(item["text"], model=item["model"])
            writer.append_sse(chunk)
            yield chunk
        elif item["kind"] == "final":
            result = item["result"]
            if result["success"]:
                chunk = sse_final(model=result["model"], finish_reason=result["finish_reason"])
                writer.append_sse(chunk)
                yield chunk
                done = sse_done()
                writer.append_sse(done)
                yield done


@app.get("/health")
def health():
    codex_bin = os.environ.get("CODEX_BIN", "codex")
    found = Path(codex_bin).exists() if os.sep in codex_bin else shutil.which(codex_bin) is not None
    return {"ok": True, "codex_bin": codex_bin, "codex_found": found}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, raw_request: Request):
    request_body = await raw_request.json()
    metadata = dict(req.metadata or {})
    for header_name, meta_name in [
        ("x-trace-id", "trace_id"),
        ("x-problem-name", "problem_name"),
        ("x-round", "round"),
        ("x-phase", "phase"),
        ("x-trace-root", "trace_root"),
    ]:
        if raw_request.headers.get(header_name) and meta_name not in metadata:
            metadata[meta_name] = raw_request.headers[header_name]
    context = build_trace_context(metadata)
    if req.stream:
        return StreamingResponse(stream_codex_chat(req, request_body, context), media_type="text/event-stream")
    result = await collect_codex(req, request_body, context)
    if not result["success"]:
        raise HTTPException(status_code=500, detail={"error": result["error"], "trace": result["trace"]})
    return {
        "id": f"chatcmpl-codex-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result["model"],
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result["text"]},
            "finish_reason": result["finish_reason"],
        }],
    }


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("CODEX_HOST", "127.0.0.1")
    port = _env_int("CODEX_PORT", 8002)
    print(f"[serve_codex] serving on http://{host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
```

- [ ] **Step 4: Run endpoint tests and confirm they pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_serve_codex.py -q
```

Expected: all tests in `test_serve_codex.py` pass.

- [ ] **Step 5: Commit Task 4**

Run:

```bash
git add distill/serve_codex.py distill/geak/tests/test_serve_codex.py
git commit -m "Serve Codex through OpenAI chat API"
```

## Task 5: Pass Trace Metadata Through the Existing Client and GEAK Loop

**Files:**
- Modify: `distill/opus_client.py`
- Modify: `distill/geak/geak_loop.py`
- Modify: `distill/geak/run_set.py`
- Modify: `distill/geak/tests/test_geak_loop.py`

- [ ] **Step 1: Write failing tests for metadata forwarding and transcript fields**

Append these tests to `distill/geak/tests/test_geak_loop.py`:

```python
def test_goal_loop_passes_generation_metadata_and_records_trace(monkeypatch, tmp_path):
    monkeypatch.setenv("GEN_TRACE_ROOT", str(tmp_path / "traces"))
    seen = []

    def ask(messages, metadata=None):
        seen.append(metadata)
        return "```python\nclass ModelNew:\n    pass\n```", ""

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 1.0, "compiled": True, "decoy_kernel": False}

    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: [], goal="correct", max_rounds=1)
    assert seen[0]["problem_name"] == PROB["name"]
    assert seen[0]["round"] == 0
    assert seen[0]["phase"] == "correct"
    assert seen[0]["trace_root"] == str(tmp_path / "traces")
    rec = res["rounds"][0]
    assert rec["generation_trace_id"] == seen[0]["trace_id"]
    assert rec["generation_trace_dir"].endswith(seen[0]["trace_id"])


def test_goal_loop_still_supports_ask_without_metadata(monkeypatch):
    monkeypatch.delenv("GEN_TRACE_ROOT", raising=False)
    calls = {"n": 0}

    def ask(messages):
        calls["n"] += 1
        return "```python\nclass ModelNew:\n    pass\n```", ""

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 1.0, "compiled": True, "decoy_kernel": False}

    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: [], goal="correct", max_rounds=1)
    assert calls["n"] == 1
    assert res["rounds"][0]["generation_trace_id"] is not None
```

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_geak_loop.py -q
```

Expected: fails because generation trace fields are not recorded.

- [ ] **Step 3: Add metadata support to `opus_client.py`**

Change `ask_opus` signature and payload creation:

```python
def ask_opus(messages: list, *, model: str = MODEL,
             inactivity_timeout: int = 120, hard_cap: int = 1200,
             retries: int = 1, metadata: dict | None = None):
    payload_obj = {"model": model, "messages": messages, "stream": True}
    if metadata is not None:
        payload_obj["metadata"] = metadata
    payload = json.dumps(payload_obj).encode("utf-8")
```

Keep the rest of the function unchanged.

- [ ] **Step 4: Add trace metadata helpers and optional ask forwarding**

Add these helpers to `distill/geak/geak_loop.py` near `_retrieve_templates`:

```python
def _trace_component(value, default="unknown"):
    text = str(value).strip() if value is not None else ""
    if not text:
        return default
    return "".join(ch if ch.isalnum() or ch in "_.=-" else "_" for ch in text).strip("._") or default


def _generation_metadata(name, phase, round_index):
    trace_id = f"{_trace_component(name)}_{_trace_component(phase)}_r{round_index}_{uuid.uuid4().hex[:8]}"
    meta = {
        "problem_name": name,
        "phase": phase,
        "round": round_index,
        "trace_id": trace_id,
    }
    trace_root = os.environ.get("GEN_TRACE_ROOT")
    if trace_root:
        meta["trace_root"] = trace_root
        meta["trace_dir"] = os.path.join(
            trace_root,
            _trace_component(name),
            f"round_{round_index}_{trace_id}",
        )
    return meta


def _ask_model(ask_fn, messages, metadata):
    try:
        sig = inspect.signature(ask_fn)
    except (TypeError, ValueError):
        return ask_fn(messages)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()) or "metadata" in sig.parameters:
        return ask_fn(messages, metadata=metadata)
    return ask_fn(messages)
```

Change `_record` signature and record body:

```python
def _record(rounds, ev, code, phase, r, preflight=None, feedback_text=None,
            opus_error=None, failure_category=None, generation_metadata=None):
    rec = {
        "phase": phase,
        "round": r,
        "eval": ev,
        "kernel_code": code,
        "preflight": preflight,
        "failure_category": failure_category if failure_category is not None else classify_verdict(ev),
        "feedback_text": feedback_text,
        "generation_trace_id": (generation_metadata or {}).get("trace_id"),
        "generation_trace_dir": (generation_metadata or {}).get("trace_dir"),
    }
```

In each ask site, create metadata before calling ask:

```python
generation_metadata = _generation_metadata(name, goal, r)
try:
    text, _ = _ask_model(ask_fn, messages, generation_metadata)
except Exception as e:
    _record(rounds, None, None, goal, r, opus_error=str(e),
            failure_category="ask_error", generation_metadata=generation_metadata)
    break
```

Pass `generation_metadata=generation_metadata` to the later successful `_record`
call in the same round. Apply the same pattern in the legacy correctness and
optimize loops, using phases `"correctness"` and `"optimize"`.

- [ ] **Step 5: Update `run_set.py` ask wrapper**

Change `ask_fn` in `distill/geak/run_set.py`:

```python
def ask_fn(messages, metadata=None):
    return ask_opus(messages, inactivity_timeout=600, hard_cap=3600, retries=0,
                    metadata=metadata)
```

- [ ] **Step 6: Run GEAK loop tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_geak_loop.py distill/geak/tests/test_run_set_eval_backend.py -q
```

Expected: all selected tests pass.

- [ ] **Step 7: Commit Task 5**

Run:

```bash
git add distill/opus_client.py distill/geak/geak_loop.py distill/geak/run_set.py distill/geak/tests/test_geak_loop.py
git commit -m "Pass generation trace metadata through GEAK"
```

## Task 6: Add Codex Backend Startup to the NPU Run Script

**Files:**
- Modify: `distill/geak/run_npu_conv10_xhigh.sh`

- [ ] **Step 1: Add shell syntax check before editing**

Run:

```bash
bash -n distill/geak/run_npu_conv10_xhigh.sh
```

Expected: exits `0`.

- [ ] **Step 2: Modify backend variables and service functions**

In `distill/geak/run_npu_conv10_xhigh.sh`, add variables near the existing Opus variables:

```bash
GEN_BACKEND="${GEN_BACKEND:-opus}"
CODEX_HOST="${CODEX_HOST:-127.0.0.1}"
CODEX_PORT="${CODEX_PORT:-8002}"
CODEX_MODEL="${CODEX_MODEL:-gpt-5.4}"
CODEX_SCRATCH="${CODEX_SCRATCH:-/tmp/codex_server_scratch}"
RESTART_CODEX="${RESTART_CODEX:-0}"
```

Add these functions after `find_opus_pids`:

```bash
find_codex_pids() {
  ps -eo pid,args | awk -v script="${REPO}/distill/serve_codex.py" '$0 ~ script && $0 !~ /awk/ {print $1}'
}

start_codex() {
  mkdir -p "$CODEX_SCRATCH"
  (
    cd "$CODEX_SCRATCH"
    CODEX_HOST="$CODEX_HOST" \
      CODEX_PORT="$CODEX_PORT" \
      CODEX_MODEL="$CODEX_MODEL" \
      CODEX_CWD="$CODEX_SCRATCH" \
      GEN_TRACE_ROOT="${EXP}/${OUT_DIR}/codex_traces" \
      setsid nohup "$PY" "$REPO/distill/serve_codex.py" \
        >> "$CODEX_SCRATCH/serve_codex.log" 2>&1 &
    echo $! > "$CODEX_SCRATCH/serve_codex.pid"
  )
  sleep 2
  echo "[npu-conv10] started serve_codex pid=$(cat "$CODEX_SCRATCH/serve_codex.pid") model=$CODEX_MODEL port=$CODEX_PORT"
}
```

Wrap the existing Opus startup block in:

```bash
if [[ "$GEN_BACKEND" == "codex" ]]; then
  OPUS_URL="http://${CODEX_HOST}:${CODEX_PORT}"
  OPUS_MODEL="$CODEX_MODEL"
  export GEN_TRACE_ROOT="${EXP}/${OUT_DIR}/codex_traces"
  mapfile -t CODEX_PIDS < <(find_codex_pids)
  if (( ${#CODEX_PIDS[@]} > 0 )); then
    if [[ "$RESTART_CODEX" == "1" ]]; then
      echo "[npu-conv10] restarting existing serve_codex pids: ${CODEX_PIDS[*]}"
      for pid in "${CODEX_PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
      done
      sleep 2
      start_codex
    else
      echo "[npu-conv10] reusing serve_codex pids: ${CODEX_PIDS[*]} model=$CODEX_MODEL port=$CODEX_PORT"
    fi
  else
    start_codex
  fi
else
  # existing Opus startup block remains here
fi
```

In the launch environment, export `GEN_TRACE_ROOT` along with the existing variables:

```bash
export OPUS_URL OPUS_MODEL EVAL_BACKEND=npu_remote RELAY_URL RELAY_TOKEN GEN_TRACE_ROOT
```

Update the launch summary to print `gen_backend`, `opus_url`, and `trace_root`.

- [ ] **Step 3: Run shell syntax check**

Run:

```bash
bash -n distill/geak/run_npu_conv10_xhigh.sh
```

Expected: exits `0`.

- [ ] **Step 4: Commit Task 6**

Run:

```bash
git add distill/geak/run_npu_conv10_xhigh.sh
git commit -m "Add Codex backend launcher"
```

## Task 7: Full Verification and Smoke Commands

**Files:**
- No source files unless a previous task exposed a defect.

- [ ] **Step 1: Run focused tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest \
  distill/geak/tests/test_serve_codex.py \
  distill/geak/tests/test_geak_loop.py \
  distill/geak/tests/test_run_set_eval_backend.py \
  -q
```

Expected: all selected tests pass.

- [ ] **Step 2: Run full GEAK tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests -q
```

Expected: all GEAK tests pass.

- [ ] **Step 3: Compile modified Python files**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m py_compile \
  distill/serve_codex.py \
  distill/opus_client.py \
  distill/geak/geak_loop.py \
  distill/geak/run_set.py
```

Expected: exits `0`.

- [ ] **Step 4: Run local Codex health smoke if Codex auth is available**

Run:

```bash
CODEX_PORT=8002 CODEX_CWD=/tmp/codex_server_scratch \
  /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 distill/serve_codex.py
```

In another shell, run:

```bash
curl -s http://127.0.0.1:8002/health
```

Expected: JSON includes `"ok": true`. If `codex_found` is false, install or fix the Codex CLI path before running a generation experiment.

- [ ] **Step 5: Run one local generation smoke if Codex auth is available**

Run:

```bash
OPUS_URL=http://127.0.0.1:8002 OPUS_MODEL=gpt-5.4 \
  /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 distill/opus_client.py
```

Expected: prints a raw response containing a Python code block and an extracted code block. Confirm a trace directory exists under `/tmp/serve_codex_traces` unless `GEN_TRACE_ROOT` was set.

- [ ] **Step 6: Commit any smoke-fix changes**

If smoke tests required source changes, run:

```bash
git add distill/serve_codex.py distill/opus_client.py distill/geak/geak_loop.py distill/geak/run_set.py distill/geak/run_npu_conv10_xhigh.sh distill/geak/tests/test_serve_codex.py distill/geak/tests/test_geak_loop.py
git commit -m "Stabilize Codex trace smoke path"
```

If no changes were needed, skip this commit.

## Task 8: One-Problem Remote NPU Validation

**Files:**
- No source files unless validation reveals a defect.

- [ ] **Step 1: Confirm relay env is loaded without printing secrets**

Run:

```bash
source cluster/queue-relay/.relay.env
test -n "$RELAY_TOKEN"
PYTHONPATH=cluster/queue-relay /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 cluster/queue-relay/relay_client.py stats
```

Expected: relay stats JSON is returned, and token value is not printed.

- [ ] **Step 2: Run one problem through Codex and remote NPU**

Run:

```bash
source cluster/queue-relay/.relay.env
OUT_NAME=npu_conv1_codex_trace_$(date +%Y%m%d_%H%M%S) \
GEN_BACKEND=codex \
RESTART_CODEX=1 \
LIMIT=1 \
GOAL=correct \
MAX_ROUNDS=1 \
RELAY_URL="$RELAY_URL" \
RELAY_TOKEN="$RELAY_TOKEN" \
bash distill/geak/run_npu_conv10_xhigh.sh
```

Expected: the script prints a `run_set pid`, a log path, and an output directory.

- [ ] **Step 3: Monitor completion**

Run:

```bash
tail -f distill/logs/${OUT_NAME}.log
```

Expected: the log reaches `DONE`, or records a GEAK `ask_error` with a `generation_trace_id`.

- [ ] **Step 4: Check result and trace linkage**

Run:

```bash
find distill/results/${OUT_NAME} -maxdepth 4 -type f | sort
```

Expected: output includes `results.jsonl`, one transcript JSON, and a `codex_traces/.../codex_events.jsonl` file.

- [ ] **Step 5: Check relay queues drain**

Run:

```bash
PYTHONPATH=cluster/queue-relay /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 cluster/queue-relay/relay_client.py stats
```

Expected: `code_queue` and `result_queue` are both `0` after the worker finishes.

- [ ] **Step 6: Commit validation fixes only if needed**

If validation required source changes, commit the changed source and test files:

```bash
git add distill/serve_codex.py distill/opus_client.py distill/geak/geak_loop.py distill/geak/run_set.py distill/geak/run_npu_conv10_xhigh.sh distill/geak/tests
git commit -m "Fix Codex remote NPU validation path"
```

If only result files were produced, do not commit them unless the user explicitly asks to archive experiment results.
