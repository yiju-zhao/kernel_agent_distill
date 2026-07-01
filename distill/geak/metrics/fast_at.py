"""Fast@X metric helper.

Ported from the drkernel-verl RL recipe (recipe/drkernel/rewards/fast_at.py) so
Fast@X numbers match the RL-side metrics.

Fast@X = fraction of kernels that PASS correctness checks AND achieve at least
X-times speedup over the Torch reference. Per-trajectory we emit a 0/1 indicator
for each X; the mean across prompts (via the pass@k aggregator) recovers the
Fast@X fraction.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

# Default speedup thresholds (x-factor over Torch reference) when no override.
FAST_AT_X_THRESHOLDS: tuple[float, ...] = (0.4, 0.6, 0.8, 1.0, 1.2)

# Key prefix for Fast@X indicators.
FAST_AT_KEY_PREFIX = "Fast@"


def fast_at_key(threshold: float) -> str:
    """Stable key for the Fast@<threshold> indicator (e.g. ``Fast@1.0``)."""
    return f"{FAST_AT_KEY_PREFIX}{threshold:.1f}"


def resolve_thresholds(thresholds: Any) -> tuple[float, ...]:
    """Normalize a config-provided thresholds value into a tuple of floats.

    Accepts ``None`` (use defaults) or any iterable of numbers. Non-numeric /
    empty inputs fall back to ``FAST_AT_X_THRESHOLDS``.
    """
    if thresholds is None:
        return FAST_AT_X_THRESHOLDS
    if isinstance(thresholds, (str, bytes)):
        return FAST_AT_X_THRESHOLDS
    try:
        out = tuple(float(x) for x in thresholds)
    except (TypeError, ValueError):
        return FAST_AT_X_THRESHOLDS
    return out or FAST_AT_X_THRESHOLDS


def compute_fast_at_indicators(
    correctness: Any,
    speedup: Any,
    thresholds: Iterable[float] | Sequence[float] | None = None,
) -> dict[str, float]:
    """Per-trajectory Fast@X indicators.

    Args:
        correctness: truthy iff the kernel passed correctness checks.
        speedup: x-factor over the Torch reference; ``None`` is treated as 0.
        thresholds: list of X values to emit. ``None`` -> ``FAST_AT_X_THRESHOLDS``.

    Returns:
        Mapping ``{"Fast@<X>": 1.0|0.0}`` for every X in ``thresholds``.
    """
    is_correct = bool(correctness)
    try:
        speedup_val = float(speedup) if speedup is not None else 0.0
    except (TypeError, ValueError):
        speedup_val = 0.0

    xs = resolve_thresholds(thresholds)
    return {
        fast_at_key(x): 1.0 if (is_correct and speedup_val >= x) else 0.0
        for x in xs
    }
