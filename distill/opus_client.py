#!/usr/bin/env python3
"""Call Opus through the OpenAI-compatible claude-code-server wrapper.

The wrapper is stateless: it collapses the messages list into one
"System:/Human:/Assistant:" prompt and runs `claude -p` fresh each call. To
iterate, we keep the transcript client-side and resend the whole list.
"""
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.request

OPUS_URL = os.environ.get("OPUS_URL", "http://127.0.0.1:8000")
MODEL = os.environ.get("OPUS_MODEL", "opus")  # alias -> latest Opus (claude-opus-4-8)


def ask_opus(messages: list, *, model: str = MODEL,
             inactivity_timeout: int = 120, hard_cap: int = 1200,
             retries: int = 1):
    """Stream from the wrapper; return (response_text, thinking_text).

    Captures both the response (`content`) and the chain-of-thought (`thinking`)
    deltas. Uses an *inactivity* timeout (no bytes for `inactivity_timeout`s ==
    genuinely stuck); since thinking streams as bytes, long reasoning never
    false-fires, and a progressing response runs up to `hard_cap`. One retry
    absorbs a transient blip. Progress is logged for visibility."""
    payload = json.dumps({"model": model, "messages": messages,
                          "stream": True}).encode("utf-8")
    last_err = None
    for attempt in range(retries + 1):
        try:
            return _stream(payload, inactivity_timeout, hard_cap)
        except Exception as e:
            last_err = e
            sys.stdout.write(f"    [opus] attempt {attempt} failed: {e}\n")
            sys.stdout.flush()
            if attempt < retries:
                time.sleep(5)
    raise last_err


def _stream(payload: bytes, inactivity_timeout: int, hard_cap: int):
    """Stream the SSE response, accumulating content + thinking.

    Design rule: already-received output is NEVER discarded. If the stream stalls
    (inactivity timeout), the connection drops, or we hit `hard_cap`, we return
    whatever has been received so far. We only raise if *nothing* usable arrived —
    a stalled tail must not throw away a complete kernel that already streamed in."""
    req = urllib.request.Request(
        f"{OPUS_URL}/v1/chat/completions", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    resp_parts, think_parts = [], []
    start = last_log = time.time()
    ended = None  # reason the stream ended early (if not a clean [DONE])
    # Watchdog: the urlopen socket timeout does NOT fire when the wrapper wedges the
    # connection open after `claude -p` exits (keepalive bytes never complete a line, so
    # readline() blocks in poll() forever — past hard_cap). An independent wall-clock
    # thread force-closes the socket so the blocked read raises and we hit the salvage
    # path. `last_line` tracks any raw line (not just content), so a legit long tool-call
    # gen that keeps streaming lines never trips inactivity; genuine silence does.
    last_line = [time.time()]
    ended_box = [None]
    stop_watch = threading.Event()
    r_box = [None]

    def _watchdog():
        while not stop_watch.wait(1.0):
            now = time.time()
            if now - start > hard_cap:
                ended_box[0] = f"hard cap {hard_cap}s"
            elif now - last_line[0] > inactivity_timeout:
                ended_box[0] = f"inactivity {inactivity_timeout}s"
            else:
                continue
            r = r_box[0]
            if r is not None:
                # Only shut the socket down to unblock the read; leave r.close() to the
                # main thread's finally, else the two race and readline() hits fp=None.
                try:
                    r.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                except Exception:  # noqa: BLE001
                    pass
            return

    try:
        r = urllib.request.urlopen(req, timeout=inactivity_timeout)
        r_box[0] = r
        watch = threading.Thread(target=_watchdog, daemon=True)
        watch.start()
        try:
            for raw in r:
                last_line[0] = time.time()
                if time.time() - start > hard_cap:
                    ended = f"hard cap {hard_cap}s"
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    delta = json.loads(body)["choices"][0].get("delta", {})
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if delta.get("content"):
                    resp_parts.append(delta["content"])
                elif delta.get("thinking"):
                    think_parts.append(delta["thinking"])
                now = time.time()
                if now - last_log >= 15:
                    sys.stdout.write(
                        f"    [opus] streaming: think "
                        f"{sum(len(p) for p in think_parts)}c, resp "
                        f"{sum(len(p) for p in resp_parts)}c, {now - start:.0f}s\n")
                    sys.stdout.flush()
                    last_log = now
        finally:
            stop_watch.set()
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass
    except (TimeoutError, OSError) as e:
        # inactivity timeout / connection drop / watchdog force-close — keep what we got
        ended = ended_box[0] or f"{type(e).__name__}: {e}"
    # watchdog shutdown can surface as a clean EOF (readline returns b'') rather than an
    # exception; still record why so the salvage is logged.
    if ended is None and ended_box[0] is not None:
        ended = ended_box[0]

    resp = "".join(resp_parts)
    think = "".join(think_parts)
    if resp.strip():
        if ended:
            sys.stdout.write(
                f"    [opus] stream ended early ({ended}); SALVAGED resp "
                f"{len(resp)}c, think {len(think)}c\n")
            sys.stdout.flush()
        return resp, think
    # nothing usable arrived — signal failure so the caller records it
    raise TimeoutError(f"no response content ({ended or 'empty stream'}); think {len(think)}c")


def extract_last_code_block(text: str) -> str:
    """Mirror kernel_reward.py:extract_kernel_code — take the last fenced block."""
    blocks = re.findall(r"```(?:\w+)?\s*\n?(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


if __name__ == "__main__":
    # Gate B: Opus path sanity. Confirm the server returns text and extraction works.
    msgs = [{"role": "user",
             "content": "Reply with only a python code block that prints hi. "
                        "No prose."}]
    out = ask_opus(msgs)
    print("[gateB] raw response:\n", out)
    print("[gateB] extracted code block:\n", extract_last_code_block(out))
