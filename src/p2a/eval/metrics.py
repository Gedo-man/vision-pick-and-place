"""Aggregation helpers for trial batches."""

from __future__ import annotations

import math


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def summarize_rate(successes: int, n: int) -> dict:
    lo, hi = wilson_interval(successes, n)
    return {
        "successes": successes,
        "trials": n,
        "rate": successes / n if n else 0.0,
        "ci95": [round(lo, 4), round(hi, 4)],
    }
