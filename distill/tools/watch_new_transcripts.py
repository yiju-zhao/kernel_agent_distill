#!/usr/bin/env python3
"""Emit one line per newly-completed probe transcript, for the Monitor tool.

Usage: watch_new_transcripts.py <transcripts_dir> <probe_pid> [poll_secs]
Baselines on the transcripts already present, then prints one line each time a
new one lands. Exits when 100 transcripts exist or the probe pid disappears.
"""
import json
import os
import sys
import time

tdir = sys.argv[1]
pid = int(sys.argv[2])
poll = int(sys.argv[3]) if len(sys.argv) > 3 else 12


def alive(p):
    try:
        os.kill(p, 0)
        return True
    except OSError:
        return False


def listj():
    try:
        return {fn for fn in os.listdir(tdir) if fn.endswith(".json")}
    except FileNotFoundError:
        return set()


seen = listj()  # don't re-report the problems already finished before we started
while True:
    cur = listj()
    for fn in sorted(cur - seen):
        try:
            r = json.load(open(os.path.join(tdir, fn)))
            b = r["best"]
            sp = f"{b['speedup']:.2f}x" if b.get("speedup") is not None else "-"
            mark = "OK  " if b["correct"] else "FAIL"
            print(f"[{len(cur)}/100] {mark} {r['name']}  "
                  f"speedup={sp} rounds={r['n_rounds']}", flush=True)
        except Exception as e:
            print(f"[?] new transcript {fn} (parse error: {e})", flush=True)
    seen = cur
    if len(cur) >= 100:
        print("=== ALL 100 DONE ===", flush=True)
        break
    if not alive(pid):
        print(f"=== probe EXITED early (transcripts={len(cur)}/100) ===", flush=True)
        break
    time.sleep(poll)
