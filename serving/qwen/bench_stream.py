#!/usr/bin/env python3
# Single-stream benchmark that SEPARATES prefill (TTFT) from decode, per Artificial Analysis defs:
#   TTFT         = time to first token (prefill)
#   output speed = (output_tokens - 1) / (t_last - t_first)   <- decode rate, EXCLUDES TTFT
#   e2e tok/s    = output_tokens / total_time                 <- conflates prefill+decode (don't quote as "tok/s")
# Usage: bench_stream.py http://IP:8000/v1/chat/completions [max_tokens] [--think]
import sys, time, json, urllib.request
URL = sys.argv[1]
MX  = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 256
THINK = "--think" in sys.argv

def stream(prompt):
    body = {"model": "qwen3.6-27b", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MX, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}}
    if not THINK:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); tf = None; tl = None; n = 0; usage = None
    for raw in urllib.request.urlopen(req, timeout=600):
        line = raw.decode("utf-8", "ignore").strip()
        if not line.startswith("data:"):
            continue
        d = line[5:].strip()
        if d == "[DONE]":
            break
        try:
            o = json.loads(d)
        except Exception:
            continue
        if o.get("usage"):
            usage = o["usage"]
        ch = o.get("choices") or []
        if ch and (ch[0].get("delta", {}) or {}).get("content"):
            now = time.time(); tf = tf or now; tl = now; n += 1
    ct = usage["completion_tokens"] if usage else n
    ttft = tf - t0
    dec = tl - tf if (tl and tf and tl > tf) else float("nan")
    return ct, ttft, (ct - 1) / dec if dec == dec and dec > 0 else float("nan"), ct / (tl - t0)

PROMPTS = {
    "open chat":     "Explain how HTTPS works in ~200 words.",
    "predictable":   "List the integers from 1 to 150, one per line.",
}
stream("hi")  # warm up
print(f"  {'workload':14s} {'TTFT(s)':>8} {'output tok/s':>13} {'e2e tok/s':>10}")
for label, p in PROMPTS.items():
    ct, ttft, dec, e2e = stream(p)
    print(f"  {label:14s} {ttft:8.3f} {dec:13.1f} {e2e:10.1f}   (out={ct})")
