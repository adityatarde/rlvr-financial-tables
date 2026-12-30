"""Small statistics helpers used by every report.

Wilson interval. An accuracy measured on n items is an estimate with sampling
error. The textbook interval p +/- 1.96 * sqrt(p(1-p)/n) misbehaves near 0 and 1
(it can go below 0 or above 1, and is too narrow there). The Wilson score
interval fixes both, so it is the standard choice for a proportion.

pass@k. Given n sampled answers to one item of which c are correct, the unbiased
estimate of "at least one of k samples is correct" is 1 - C(n-c, k) / C(n, k)
(Chen et al., 2021, the Codex paper). With k = n it is 1 if any sample is right.
"""

from __future__ import annotations

import math


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Returns (p, low, high), with low <= p <= high guaranteed. At 0 or n
    successes the closed form gives an endpoint a floating-point hair away from
    0 or 1 (wilson(108, 108) gave high = 0.9999999999999998 < p), which breaks
    error bars, so the endpoints are clamped."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    low = 0.0 if successes == 0 else min(p, max(0.0, centre - half))
    high = 1.0 if successes == n else max(p, min(1.0, centre + half))
    return p, low, high


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct. Requires k <= n."""
    if k > n:
        raise ValueError(f"pass@{k} needs at least {k} samples, got {n}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)
