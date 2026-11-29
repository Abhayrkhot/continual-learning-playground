"""Small, dependency-free statistics used in every summary: Wilson intervals for accuracies and
paired bootstrap / exact McNemar tests for comparing two runs on the same samples."""

from __future__ import annotations

import math
from collections.abc import Sequence


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def paired_bootstrap(
    a: Sequence[bool], b: Sequence[bool], iters: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (b - a) with a 95% percentile interval, resampling samples with replacement."""
    import numpy as np

    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    n = len(a)
    if n == 0:
        return (0.0, 0.0, 0.0)
    diffs = np.asarray(b, dtype=np.int8) - np.asarray(a, dtype=np.int8)
    rng = np.random.default_rng(seed)
    means = np.empty(iters)
    chunk = max(1, 2_000_000 // n)
    for i in range(0, iters, chunk):
        m = min(chunk, iters - i)
        idx = rng.integers(0, n, size=(m, n))
        means[i : i + m] = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(diffs.mean()), float(lo), float(hi))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Two-sided exact McNemar p-value on discordant pairs."""
    b01 = sum(1 for x, y in zip(a, b, strict=True) if not x and y)
    b10 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    tail = float(sum(math.comb(n, i) for i in range(k + 1)) / (1 << n))
    return min(1.0, 2 * tail)
