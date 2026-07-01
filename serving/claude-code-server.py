import subprocess
import json
import os
import time
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI()


def _perm_flags():
    """Tool auto-approval for UNATTENDED agentic runs (e.g. the green-zone
    teacher, which must run Bash benchmarks headlessly). Opt-in via
    CLAUDE_DANGEROUSLY_SKIP_PERMISSIONS so the default path (GB10/Opus, which
    has permissions configured elsewhere) is unchanged. NOTE: Claude Code
    refuses --dangerously-skip-permissions when running as root — run the proxy
    as a non-root user."""
    return (["--dangerously-skip-permissions"]
            if os.environ.get("CLAUDE_DANGEROUSLY_SKIP_PERMISSIONS") else [])

# ---------- Pydantic models matching OpenAI chat format ----------
class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "sonnet"
    messages: List[Message]
    max_tokens: Optional[int] = 4096
    temperature: Optional[float] = 1.0
    stream: Optional[bool] = False

# ---------- Helper: convert messages to a single prompt ----------
def messages_to_prompt(messages: List[Message]) -> str:
    parts = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"System: {msg.content}")
        elif msg.role == "user":
            parts.append(f"Human: {msg.content}")
        elif msg.role == "assistant":
            parts.append(f"Assistant: {msg.content}")
        else:
            parts.append(f"{msg.role}: {msg.content}")
    return "\n\n".join(parts)

# ---------- Core: run CLI subprocess (non-streaming) ----------
def run_claude(prompt: str, model: str) -> str:
    cmd = [
        "claude",
        "-p",
        *_perm_flags(),
        "--output-format", "json",
        "--model", model,
    ]
    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"claude CLI failed (code {proc.returncode}): {detail}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return proc.stdout.strip()

    return data.get("result") or data.get("content") or ""

# ---------- Streaming generator ----------
async def run_claude_stream(prompt: str, model: str):
    cmd = [
        "claude",
        "-p",
        *_perm_flags(),
        # Explicit effort so kernel-gen calls don't inherit the session's CLAUDE_EFFORT
        # (which was xhigh -> minutes of extended thinking -> timeouts on hard kernels).
        "--effort", os.environ.get("OPUS_EFFORT", "high"),
        "--output-format", "stream-json",
        "--include-partial-messages",
        "--verbose",
        "--model", model,
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        # stream-json emits one JSON object per line; a full assistant/result
        # message for a long reasoning + big kernel easily exceeds asyncio's
        # default 64 KiB StreamReader buffer, making readline() below raise
        # "chunk is longer than limit" and silently abort the stream. Give it
        # generous headroom (64 MiB) so whole lines are always read intact.
        limit=64 * 1024 * 1024,
    )
    proc.stdin.write(prompt.encode("utf-8"))
    await proc.stdin.drain()
    proc.stdin.close()

    chat_id = f"chatcmpl-{int(time.time())}"
    created = int(time.time())

    try:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            try:
                event = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError:
                continue

            text = None
            thinking = None
            if event.get("type") == "stream_event":
                inner = event.get("event") or {}
                if inner.get("type") == "content_block_delta":
                    delta = inner.get("delta") or {}
                    dt = delta.get("type")
                    if dt == "text_delta":
                        text = delta.get("text")
                    elif dt == "thinking_delta":
                        thinking = delta.get("thinking")

            if text is None and thinking is None:
                # keepalive on non-content events (tool use, etc.) so a client
                # inactivity-timeout only fires on a genuinely stuck call
                yield ": ping\n\n"
                continue

            # text_delta -> response content; thinking_delta -> chain-of-thought.
            # Streaming both lets the client persist the CoT, and keeps bytes
            # flowing during long reasoning (no false inactivity timeout).
            delta_obj = {"content": text} if text is not None else {"thinking": thinking}
            chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": delta_obj,
                    "finish_reason": None,
                }],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        final = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()

# ---------- API endpoint ----------
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    prompt = messages_to_prompt(req.messages)

    if req.stream:
        return StreamingResponse(
            run_claude_stream(prompt, req.model),
            media_type="text/event-stream",
        )

    try:
        # Run the blocking subprocess in a worker thread so one hung `claude -p`
        # call cannot freeze the whole event loop (and thus every other request).
        response_text = await asyncio.to_thread(run_claude, prompt, req.model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "id": "chatcmpl-claude-cli",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": response_text},
            "finish_reason": "stop",
        }],
    }

# Run with: uvicorn server:app --host 0.0.0.0 --port 8000