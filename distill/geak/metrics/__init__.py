"""Evaluation metrics for the Opus+Claude-Code GEAK pipeline.

Ported from the drkernel-verl RL recipe so the teacher-side numbers are
directly comparable to the RL-side validation metrics. See docs/eval-passk.md.
"""
from geak.metrics.pass_at_k import pass_at_k_unbiased
from geak.metrics.fast_at import (
    FAST_AT_KEY_PREFIX,
    FAST_AT_X_THRESHOLDS,
    compute_fast_at_indicators,
    fast_at_key,
    resolve_thresholds,
)

__all__ = [
    "pass_at_k_unbiased",
    "compute_fast_at_indicators",
    "fast_at_key",
    "resolve_thresholds",
    "FAST_AT_KEY_PREFIX",
    "FAST_AT_X_THRESHOLDS",
]
