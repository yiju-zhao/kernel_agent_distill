#!/usr/bin/env python3
import argparse
import os
import re
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-watch")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
STEP_SCORE_RE = re.compile(
    r"step:(?P<step>\d+).*?critic/score/mean:(?P<score>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot step vs critic/score/mean from a training log.")
    parser.add_argument("log_path", type=Path, help="Path to the training log file.")
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=3600,
        help="Seconds between plots in watch mode. Default: 3600.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Render a single plot and exit.",
    )
    return parser.parse_args()


def extract_points(log_path: Path) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    scores: list[float] = []
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = ANSI_ESCAPE_RE.sub("", raw_line)
            match = STEP_SCORE_RE.search(line)
            if not match:
                continue
            steps.append(int(match.group("step")))
            scores.append(float(match.group("score")))
    return steps, scores


def render_plot(log_path: Path) -> Path | None:
    steps, scores = extract_points(log_path)
    if not steps:
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = log_path.with_suffix(f".{timestamp}.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(steps, scores, marker="o", linewidth=1.5, markersize=4)
    ax.set_title("step vs critic/score/mean")
    ax.set_xlabel("step")
    ax.set_ylabel("critic/score/mean")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_xlim(left=min(steps))
    ax.text(
        0.99,
        0.01,
        f"points={len(steps)}  last_step={steps[-1]}  last_score={scores[-1]:.6f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    log_path = args.log_path.resolve()
    if not log_path.exists():
        raise FileNotFoundError(f"log file not found: {log_path}")

    while True:
        output_path = render_plot(log_path)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if output_path is None:
            print(f"[{now}] no step/critic-score points found in {log_path}", flush=True)
        else:
            print(f"[{now}] wrote {output_path}", flush=True)

        if args.once:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
