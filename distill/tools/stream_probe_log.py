#!/usr/bin/env python3
"""Stream fine-grained probe progress (per-round) for the Monitor tool.

Tails <log> from its current end and forwards every meaningful per-round line:
problem headers, "asking Opus", "got ... evaluating", per-round correctness/
speedup, SOLVED, and Opus/eval failures + retries. Exits when <transcripts_dir>
holds 100 files or <probe_pid> disappears.

Usage: stream_probe_log.py <log> <transcripts_dir> <probe_pid> [poll_secs]
"""
import os
import sys
import time

log = sys.argv[1]
tdir = sys.argv[2]
pid = int(sys.argv[3])
poll = int(sys.argv[4]) if len(sys.argv) > 4 else 4

KEEP = ("round ", "SOLVED", "Opus call FAILED", "eval FAILED", "[opus]")


def alive(p):
    try:
        os.kill(p, 0)
        return True
    except OSError:
        return False


def ndone():
    try:
        return sum(1 for fn in os.listdir(tdir) if fn.endswith(".json"))
    except FileNotFoundError:
        return 0


f = open(log, "r", errors="replace")
f.seek(0, os.SEEK_END)  # only stream lines written from now on
buf = ""
while True:
    chunk = f.read()
    if chunk:
        buf += chunk
        lines = buf.split("\n")
        buf = lines[-1]  # carry the partial last line
        for ln in lines[:-1]:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("=== ") and "skip: already done" not in s:
                print(ln.rstrip(), flush=True)
            elif any(k in s for k in KEEP):
                print(ln.rstrip(), flush=True)
    n = ndone()
    if n >= 100:
        print("=== ALL 100 DONE ===", flush=True)
        break
    if not alive(pid):
        print(f"=== probe EXITED early (transcripts={n}/100) ===", flush=True)
        break
    time.sleep(poll)
