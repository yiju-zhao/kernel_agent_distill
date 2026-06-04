#!/usr/bin/env python3
# Tiny throughput probe for a vLLM OpenAI endpoint.
# Usage: bench.py http://IP:8000/v1/chat/completions [concurrency] [max_tokens] [--nothink]
import sys, time, json, urllib.request, concurrent.futures as cf

URL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 16
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 256
NOTHINK = "--nothink" in sys.argv

def call(i):
    body = {"model": "qwen3.6-27b",
            "messages": [{"role": "user", "content": f"Write a short paragraph about the number {i}."}],
            "max_tokens": MAXTOK, "temperature": 0.7}
    if NOTHINK:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return d["usage"]["completion_tokens"], time.time() - t0

# single-stream
ct, dt = call(0)
print(f"  single-stream: {ct} tok in {dt:.1f}s = {ct/dt:.1f} tok/s")
# concurrent
t0 = time.time()
with cf.ThreadPoolExecutor(max_workers=N) as ex:
    res = list(ex.map(call, range(1, N + 1)))
wall = time.time() - t0
toks = sum(c for c, _ in res)
print(f"  concurrent x{N}: {toks} tok in {wall:.1f}s = {toks/wall:.1f} tok/s aggregate "
      f"(nothink={NOTHINK}, maxtok={MAXTOK})")
