"""Snapshot of the GEAK-20 run: progress, per-problem results, current activity.
Usage:  /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 geak/show.py
        (or pass a different out-dir:  ... geak/show.py results/geak_20)
"""
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EXP, "results", "geak_20")
OUT = OUT if os.path.isabs(OUT) else os.path.join(EXP, OUT)
LOG = os.path.join(EXP, "logs", "run_set.log")

# is the run alive?
alive = subprocess.run(
    "ps -eo pid,etime,args | grep 'bin/python3.10 geak/run_set.py' | grep -v grep",
    shell=True, capture_output=True, text=True).stdout.strip()
print("RUN:", alive if alive else "NOT RUNNING")

# per-problem results
rows = []
for f in sorted(glob.glob(os.path.join(OUT, "transcripts", "*.json"))):
    t = json.load(open(f)); b = t.get("best") or {}
    rows.append((t["name"], b.get("correct"), b.get("ast_compliant"),
                 b.get("speedup"), b.get("rounds_to_correct"), b.get("rounds_to_best")))
print(f"\nDONE {len(rows)}/20")
print(f"{'PASS?':5} {'correct':7} {'pure':5} {'speedup':9} {'rc':3} {'rb':3}  problem")
for n, c, a, s, rc, rb in rows:
    tag = "PASS" if (c and a) else "fail"
    sp = f"{s:.3f}" if isinstance(s, (int, float)) else "-"
    print(f"{tag:5} {str(c):7} {str(a):5} {sp:9} {str(rc):3} {str(rb):3}  {n}")
npass = sum(1 for _, c, a, _, _, _ in rows if c and a)
print(f"\n=> {npass}/{len(rows)} strict-pass (correct AND pure-Triton)")

# current problem + last opus activity
cur = subprocess.run(f"grep -hE '=== [0-9]' {LOG}", shell=True,
                     capture_output=True, text=True).stdout.strip().splitlines()
print("\nCURRENT:", cur[-1] if cur else "(none)")
tail = subprocess.run(f"tail -n 3 {LOG}", shell=True, capture_output=True, text=True).stdout.strip()
print("LAST LOG:\n" + tail)
