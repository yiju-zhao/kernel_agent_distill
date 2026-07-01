"""Unbiased pass@k estimator.

Ported VERBATIM from the drkernel-verl RL recipe
(recipe/drkernel/trainer/drkernel_async_rollouter.py :: pass_at_k_unbiased)
so pass@k numbers computed here match the RL-side validation bit-for-bit.

Reference: Chen et al., 2021, "Evaluating Large Language Models Trained on Code".
"""
from __future__ import annotations


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator:

        pass@k = E[ 1 - C(n-c, k) / C(n, k) ] = 1 - prod_{i=n-c+1}^{n} (1 - k/i)

    where ``n`` = #samples drawn per prompt and ``c`` = #samples that hit the
    indicator. Computed in the numerically stable product form. For k=1 this
    reduces to the per-sample success rate c/n; for k>=n it reduces to the naive
    any-of-n indicator (1 iff c>0).
    """
    n, c, k = int(n), int(c), min(int(k), int(n))
    if n <= 0 or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod
