#!/usr/bin/env python3
"""View the tool calls the Opus kernel-gen sessions make.

The serve_opus proxy runs `claude -p` in /tmp/opus_server_scratch, so each
generation round is a Claude Code session transcript in
~/.claude/projects/-tmp-opus-server-scratch/*.jsonl. This prints the tool_use /
tool_result blocks from the newest session (default) or all recent ones.

Usage:
  python distill/tools/show_opus_tools.py            # newest session, tool calls
  python distill/tools/show_opus_tools.py --summary  # just tool-count summary
  python distill/tools/show_opus_tools.py --live     # follow: reprint newest each 5s
  python distill/tools/show_opus_tools.py <file.jsonl>
"""
import glob
import json
import os
import sys
import time

DIR = os.path.expanduser("~/.claude/projects/-tmp-opus-server-scratch")


def newest():
    files = glob.glob(os.path.join(DIR, "*.jsonl"))
    return max(files, key=os.path.getmtime) if files else None


def blocks(path):
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        msg = r.get("message") or {}
        c = msg.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict):
                    yield b


def show(path, summary=False):
    counts = {}
    rows = []
    for b in blocks(path):
        if b.get("type") == "tool_use":
            name = b.get("name")
            counts[name] = counts.get(name, 0) + 1
            inp = b.get("input", {})
            snip = inp.get("command") or inp.get("file_path") or inp.get("pattern") or str(inp)
            rows.append(f"  → {name:6} {str(snip)[:100]}")
        elif b.get("type") == "tool_result":
            out = b.get("content")
            txt = out if isinstance(out, str) else (
                out[0].get("text", "") if isinstance(out, list) and out and isinstance(out[0], dict) else "")
            rows.append(f"    ⤷ {str(txt)[:80].strip()}")
    print(f"session: {os.path.basename(path)}   tools: {counts or '(none)'}")
    if not summary:
        print("\n".join(rows))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if args:
        show(args[0], "--summary" in flags)
    elif "--live" in flags:
        while True:
            f = newest()
            os.system("clear")
            if f:
                show(f, "--summary" in flags)
            time.sleep(5)
    else:
        f = newest()
        print("(no sessions yet)" if not f else "", end="")
        if f:
            show(f, "--summary" in flags)
