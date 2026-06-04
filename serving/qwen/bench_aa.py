#!/usr/bin/env python3
# Artificial-Analysis-faithful single-stream speed test:
#   - 10k-token INPUT (o200k_base), forced >=1.5k-token OUTPUT (ignore_eos)
#   - tokens counted with tiktoken o200k_base (NOT the model's native tokenizer)
#   - TTFT and output-speed (decode, post-first-token) reported SEPARATELY
#   - median (P50) over N runs; input varied per run to avoid prefix-cache TTFT distortion
# Usage: bench_aa.py http://IP:8000/v1/chat/completions [N]
import sys, time, json, urllib.request, statistics as st, tiktoken
URL = sys.argv[1]
N   = int(sys.argv[2]) if len(sys.argv) > 2 else 5
enc = tiktoken.get_encoding("o200k_base")

base = ("Large language models process text as tokens. Inference has two phases: prefill, which "
        "reads the whole prompt in parallel and is compute-bound, and decode, which emits one token "
        "at a time and is bound by memory bandwidth. Speculative decoding drafts several future tokens "
        "with a cheap predictor and verifies them in a single forward pass, raising tokens-per-read. ")
txt = base
while len(enc.encode(txt)) < 10000:
    txt += base
BASE = enc.decode(enc.encode(txt)[:9900])   # ~9.9k tokens; +instruction/marker -> ~10k input

def run(i):
    content = f"[doc {i} seed {i*7919}] " + BASE + "\n\nWrite a long, detailed analytical essay about the concepts above; do not stop early."
    body = {"model": "qwen3.6-27b", "messages": [{"role": "user", "content": content}],
            "max_tokens": 1536, "temperature": 0.0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); times = []; text = ""; usage = None
    for raw in urllib.request.urlopen(req, timeout=900):
        line = raw.decode("utf-8", "ignore").strip()
        if not line.startswith("data:"): continue
        d = line[5:].strip()
        if d == "[DONE]": break
        try: o = json.loads(d)
        except Exception: continue
        if o.get("usage"): usage = o["usage"]
        ch = o.get("choices") or []
        if ch:
            c = (ch[0].get("delta", {}) or {}).get("content")
            if c: times.append(time.time()); text += c
    in_tok  = len(enc.encode(content))
    out_o2  = len(enc.encode(text))
    native  = usage["completion_tokens"] if usage else len(times)
    ttft    = times[0] - t0
    win     = times[-1] - times[0]
    return dict(i=i, in_tok=in_tok, out_o2=out_o2, native=native, ttft=ttft,
                ospeed_o2=out_o2 / win, ospeed_nat=native / win)

print(f"AA-faithful run: input~{len(enc.encode(BASE))} o200k tok, forced 1536-tok output, N={N}")
print(f"  {'run':>3} {'in(o200k)':>9} {'out(o200k)':>10} {'out(native)':>11} {'TTFT(s)':>8} {'out tok/s (o200k)':>18} {'out tok/s (native)':>18}")
R = []
for i in range(N):
    r = run(i); R.append(r)
    print(f"  {i:>3} {r['in_tok']:>9} {r['out_o2']:>10} {r['native']:>11} {r['ttft']:>8.2f} {r['ospeed_o2']:>18.1f} {r['ospeed_nat']:>18.1f}")
med = lambda k: st.median(x[k] for x in R)
print(f"\n  MEDIAN  TTFT = {med('ttft'):.2f}s   |   output speed = {med('ospeed_o2'):.1f} tok/s (o200k, AA-style)   |   {med('ospeed_nat'):.1f} tok/s (native)")
