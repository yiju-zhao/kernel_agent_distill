#!/usr/bin/env python3
"""
Live monitor: scan the trainer log for tool_response blocks (the user-side
prompts injected between turns of a multi-turn rollout) and verify that
`ncu_summary` appears ONLY in the turn-1 tool_response — i.e., only feedback
for the model's first (turn-0) kernel carries an NCU profile.

Why this exists: the trainer side has no special NCU rendering — KGym's
`metadata.ncu_summary` gets dumped verbatim into the JSON `Tool Response`
that becomes the next user turn. If the first-turn gate breaks anywhere
along the chain (`_process_single_turn` → `AsyncKernelRewardManager.__call__`
→ `execute_env` → `compute_kernel_reward_batch` → `reward_client` payload
→ KGym `/evaluate`), `ncu_summary` will start showing up under a Turn 2+
header, and we want to know FAST so we don't waste a multi-day RL run.

Turn-numbering convention in the trainer log:
    "Turn N | Env time: ... | Tool Response: ..."
    -> this is the START of turn N; the Tool Response shown is feedback for
       the kernel the model emitted in turn N-1.
Therefore:
    Turn 1 tool_response  ->  feedback for turn-0 kernel  ->  may have NCU
    Turn 2+ tool_response ->  feedback for turn 1+ kernel ->  MUST NOT have NCU

Output: a status line per block, plus a heartbeat every 60s with cumulative
counts. On a BAD event the script prints a loud red alert (does NOT exit;
keeps watching so we see all violations).

Usage:
    python scripts/monitor_ncu_per_turn_prompts.py <trainer.log>
    # or
    python scripts/monitor_ncu_per_turn_prompts.py --follow <trainer.log>
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import defaultdict
from typing import Iterable, Optional

RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"
RST = "\033[0m"

# Match the trainer's per-turn header. The pid prefix from Ray ANSI codes
# may precede it; we just look for the literal "Turn N | Env time" segment.
TURN_HEADER_RE = re.compile(r"Turn\s+(\d+)\s*\|\s*Env time:")
TOOL_RESPONSE_START_RE = re.compile(r"Tool Response:")
# Within a tool_response, the JSON is multiline. We stop scanning when we
# either see the next Turn header, a line that looks like a clear non-JSON
# ray pid prefix continuation paired with "Finalizing", or after a generous
# line budget. The `ncu_summary` substring is unambiguous enough that any
# occurrence within the window is real (it's the JSON key).
NCU_KEY_RE = re.compile(r'"ncu_summary"\s*:')
END_OF_BLOCK_RE = re.compile(r"Finalizing after \d+ turns|Tool Response:")

# Per-step training metric line:
#   "(... pid prefix ...) step:N - <key>:<value> - <key>:<value> - ..."
# We want global_step + a handful of headline metrics. The val-only lines
# (every key prefixed `val/`) are emitted at evaluation steps; we'll print
# those too, but flagged.
STEP_LINE_RE = re.compile(r"step:(\d+)\s+-\s+(.*)$")
# Extract a metric "<key>:<value>" from the post-`step:N - ` payload.
METRIC_RE = re.compile(r"([A-Za-z0-9_/@.+-]+):(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")

# Metric keys we surface in the step heartbeat (display label -> source key).
# Training-step keys (what actually appears in `step:N - ...` for training).
TRAIN_KEYS = [
    ("reward_mean",     "critic/rewards/mean"),
    ("correctness",     "critic/rewards_extra/correctness/mean"),
    ("compilation",     "critic/rewards_extra/compilation/mean"),
    ("decoy",           "critic/rewards_extra/is_decoy_kernel/mean"),
    ("speedup_pos",     "critic/rewards_extra/is_speedup_positive/mean"),
    ("grad_norm",       "actor/grad_norm"),
    ("policy_loss",     "actor/policy_loss"),
    ("lr",              "actor/lr"),
]
# Validation-step keys (emitted at val_before_train and every test_freq steps).
VAL_KEYS = [
    ("val/score",       "val/test_score/kernelbench_level2_validation"),
    ("val/correct@T3",  "val/kernel/best_by_turn_3/correctness_rate"),
    ("val/fast@1",      "val/kernel/best_by_turn_3/fast@1_in_all"),
    ("val/fast@1.5",    "val/kernel/best_by_turn_3/fast@1.5_in_all"),
]


def parse_step_metrics(payload: str) -> dict[str, float]:
    """Extract a dict of metrics from the right-hand side of a `step:N - ...` line."""
    out: dict[str, float] = {}
    for k, v in METRIC_RE.findall(payload):
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def fmt(v: Optional[float], digits: int = 3) -> str:
    if v is None:
        return "-"
    if abs(v) >= 1000:
        return f"{v:.0f}"
    return f"{v:.{digits}f}"


def colored(text: str, color: str) -> str:
    if os.environ.get("NO_COLOR"):
        return text
    return f"{color}{text}{RST}"


def follow(path: str) -> Iterable[str]:
    """Generator that yields lines from `path`, blocking when at EOF."""
    while not os.path.exists(path):
        time.sleep(2)
    with open(path, "r", errors="replace") as f:
        # Don't start from the beginning of a multi-GB log on attach.
        f.seek(0, os.SEEK_END)
        while True:
            line = f.readline()
            if not line:
                time.sleep(1.0)
                continue
            yield line


def scan_static(path: str) -> Iterable[str]:
    with open(path, "r", errors="replace") as f:
        for line in f:
            yield line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="trainer log path")
    ap.add_argument("--follow", action="store_true",
                    help="tail the log (default: scan static)")
    ap.add_argument("--from-start", action="store_true",
                    help="when --follow, start at beginning of file (default: tail from end)")
    ap.add_argument("--heartbeat", type=int, default=60,
                    help="heartbeat interval in seconds (0 to disable)")
    args = ap.parse_args()

    if args.follow:
        if args.from_start:
            # custom follower that reads from start then tails
            def _gen():
                while not os.path.exists(args.log):
                    time.sleep(2)
                with open(args.log, "r", errors="replace") as f:
                    while True:
                        line = f.readline()
                        if not line:
                            time.sleep(1.0)
                            continue
                        yield line
            stream = _gen()
        else:
            stream = follow(args.log)
    else:
        stream = scan_static(args.log)

    # Block-tracking state.
    current_turn: Optional[int] = None        # turn N from latest header
    in_block = False                          # inside a Tool Response block?
    block_lines = 0                           # lines consumed in current block
    block_has_ncu = False                     # ncu_summary seen in this block?
    BLOCK_LINE_BUDGET = 200                   # safety cap; real JSON is < 60 lines

    # Counters.
    counts = defaultdict(lambda: {"total": 0, "with_ncu": 0})  # by turn
    bad_events: list[str] = []
    last_heartbeat = time.time()

    # Step-time tracking. Trainer emits `step:N - ...` in *multiple* chunks per
    # step (different metric subsets across consecutive log lines). We
    # accumulate metrics into pending_* until we see a different step number
    # (or end-of-stream), then flush ONE consolidated [STEP] / [VAL] line.
    pending_step: Optional[int] = None
    pending_metrics: dict[str, float] = {}
    pending_start_t: Optional[float] = None      # time of first chunk for this step
    last_flushed_step_t: Optional[float] = None  # for inter-step elapsed
    # Counters reset at each step flush so the step report shows per-step
    # gate stats (cumulative ones are in heartbeat).
    step_window_counts = defaultdict(lambda: {"total": 0, "with_ncu": 0})
    step_window_bad = 0

    def consume_block_end(reason: str) -> None:
        nonlocal in_block, block_has_ncu, block_lines, step_window_bad
        if not in_block:
            return
        turn = current_turn if current_turn is not None else -1
        counts[turn]["total"] += 1
        step_window_counts[turn]["total"] += 1
        if block_has_ncu:
            counts[turn]["with_ncu"] += 1
            step_window_counts[turn]["with_ncu"] += 1

        # Verdict for this block.
        if turn == 1 and block_has_ncu:
            tag = colored("OK ", GREEN)
            note = "first-turn kernel feedback contains NCU summary — expected"
        elif turn == 1 and not block_has_ncu:
            tag = colored("OK ", GREEN)
            note = "first-turn feedback has no NCU (kernel probably failed correctness)"
        elif turn >= 2 and block_has_ncu:
            tag = colored("BAD", RED)
            note = colored(f"NCU LEAKED into turn-{turn} feedback (gate broken!)", RED)
            bad_events.append(f"turn={turn} block_end_reason={reason}")
            step_window_bad += 1
        elif turn >= 2 and not block_has_ncu:
            tag = colored("OK ", GREEN)
            note = f"turn-{turn} feedback has no NCU — expected"
        else:
            tag = colored("?? ", YELLOW)
            note = f"turn={turn} ncu={block_has_ncu} (unparseable turn idx)"

        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] [{tag}] turn={turn:<2} ncu_in_feedback={block_has_ncu} "
              f"({reason}; consumed {block_lines} lines) — {note}", flush=True)

        in_block = False
        block_has_ncu = False
        block_lines = 0

    def report_step(step_n: int, metrics: dict[str, float], elapsed: Optional[float]) -> None:
        """Print one line per step with timing + headline metrics."""
        ts = time.strftime("%H:%M:%S")
        et_str = f"{elapsed:.1f}s" if elapsed is not None else "?"

        is_val_line = any(k.startswith("val/") for k in metrics)
        keys = VAL_KEYS if is_val_line else TRAIN_KEYS
        parts = [f"{label}={fmt(metrics.get(src))}" for (label, src) in keys]

        # Per-step gate window summary.
        gate_summary = []
        for turn, c in sorted(step_window_counts.items()):
            gate_summary.append(f"t{turn}:{c['with_ncu']}/{c['total']}")
        bad_str = colored(f"BAD={step_window_bad}", RED) if step_window_bad else colored("BAD=0", GREEN)
        kind = colored("VAL ", YELLOW) if is_val_line else colored("STEP", GREEN)
        print(
            f"[{ts}] [{kind}] step={step_n:>4} elapsed={et_str:>7}  "
            f"{'  '.join(parts)}  | gate(ncu/total): {' '.join(gate_summary) if gate_summary else '(none)'}  {bad_str}",
            flush=True,
        )

    def heartbeat():
        nonlocal last_heartbeat
        ts = time.strftime("%H:%M:%S")
        items = sorted(counts.items(), key=lambda kv: kv[0])
        parts = []
        for turn, c in items:
            t = c["total"]
            n = c["with_ncu"]
            parts.append(f"turn{turn}={n}/{t}")
        bad = len(bad_events)
        bad_str = colored(f"BAD={bad}", RED) if bad else colored("BAD=0", GREEN)
        print(f"[{ts}] [HEARTBEAT] {bad_str}  {'  '.join(parts) if parts else '(no blocks seen yet)'}",
              flush=True)
        last_heartbeat = time.time()

    print(f"[{time.strftime('%H:%M:%S')}] monitor started on {args.log}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] rules:", flush=True)
    print(f"  Turn 1 tool_response  -> feedback for turn-0 kernel  -> MAY contain ncu_summary", flush=True)
    print(f"  Turn 2+ tool_response -> feedback for turn>=1 kernel -> MUST NOT contain ncu_summary", flush=True)
    print("", flush=True)

    try:
        for line in stream:
            # Heartbeat (only on lines so we don't burn CPU when log is idle).
            if args.heartbeat and time.time() - last_heartbeat >= args.heartbeat:
                heartbeat()

            # Step metric line — accumulate chunks for this step and flush
            # once on step boundary.
            sm = STEP_LINE_RE.search(line)
            if sm:
                step_n = int(sm.group(1))
                payload = sm.group(2)
                chunk_metrics = parse_step_metrics(payload)
                now = time.time()
                if pending_step is None:
                    pending_step = step_n
                    pending_metrics = dict(chunk_metrics)
                    pending_start_t = now
                elif step_n == pending_step:
                    # Merge new chunk's metrics into pending.
                    pending_metrics.update(chunk_metrics)
                else:
                    # Different step number -> flush previous, start new.
                    consume_block_end("step-boundary")
                    elapsed = (now - last_flushed_step_t) if last_flushed_step_t is not None else None
                    report_step(pending_step, pending_metrics, elapsed)
                    step_window_counts.clear()
                    step_window_bad = 0
                    last_flushed_step_t = now
                    pending_step = step_n
                    pending_metrics = dict(chunk_metrics)
                    pending_start_t = now
                continue

            m = TURN_HEADER_RE.search(line)
            if m:
                # A new Turn header. End any in-progress block first.
                consume_block_end("turn-header")
                current_turn = int(m.group(1))
                # Note: TURN header line itself can contain "Tool Response:"
                if TOOL_RESPONSE_START_RE.search(line):
                    in_block = True
                    block_lines = 0
                    block_has_ncu = False
                continue

            if not in_block:
                # Look for a stand-alone Tool Response header (some logs put
                # it on its own line after the turn header). Without a known
                # turn we can't classify, so we ignore.
                continue

            block_lines += 1
            if NCU_KEY_RE.search(line):
                block_has_ncu = True

            # Heuristics to end the block. The JSON dump uses indent=2 and
            # closes with a single "}" at column 0 of the captured text (but
            # there's an ANSI-pid prefix from Ray, so we just look for "  }"
            # or "}" alone after the metadata).
            stripped = line.rstrip("\n").rstrip()
            # Heuristic: the *outermost* `}` closes the env_state JSON dump.
            # The JSON has nested objects so a sole "}" line triggers on inner
            # braces too — but since a new block only starts on Tool Response /
            # turn-header, closing early just means we may miss a few late
            # lines, none of which would carry ncu_summary (the JSON key is
            # always seen earlier within the dump if present).
            if re.match(r"^\s*}\s*$", stripped) and block_lines >= 30:
                consume_block_end("json-close")
            if block_lines > BLOCK_LINE_BUDGET:
                consume_block_end("budget-exhausted")
            if END_OF_BLOCK_RE.search(line) and not TOOL_RESPONSE_START_RE.search(line):
                consume_block_end("finalizing")

    except KeyboardInterrupt:
        pass

    # Final close + summary.
    consume_block_end("eof")
    if pending_step is not None:
        elapsed = (time.time() - last_flushed_step_t) if last_flushed_step_t is not None else None
        report_step(pending_step, pending_metrics, elapsed)
    print("", flush=True)
    heartbeat()
    if bad_events:
        print(colored(f"!!! {len(bad_events)} VIOLATIONS:", RED), flush=True)
        for e in bad_events:
            print(f"  - {e}", flush=True)
        sys.exit(1)
    print(colored("no violations", GREEN), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
