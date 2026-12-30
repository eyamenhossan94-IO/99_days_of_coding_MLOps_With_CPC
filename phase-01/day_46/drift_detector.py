"""Population Stability Index (PSI) data drift detector."""

from __future__ import annotations

import math
from typing import Sequence


def compute_psi(
    expected: Sequence[float],
    actual: Sequence[float],
    n_bins: int = 5,
    eps: float = 1e-6,
) -> float:
    if len(expected) < 2 or len(actual) < 2 or n_bins < 2:
        raise ValueError("expected and actual need >= 2 samples and n_bins >= 2.")
    ordered = sorted(expected)
    edges = [
        ordered[min(len(ordered) - 1, round(i * (len(ordered) - 1) / n_bins))]
        for i in range(n_bins + 1)
    ]
    edges[0] = float("-inf")
    edges[-1] = float("inf")

    def bin_proportions(values: Sequence[float]) -> list[float]:
        counts = [0] * n_bins
        for v in values:
            for b in range(n_bins):
                if edges[b] <= v <= edges[b + 1] if b == n_bins - 1 else edges[b] <= v < edges[b + 1]:
                    counts[b] += 1
                    break
        total = len(values)
        return [max(eps, c / total) for c in counts]

    exp_p = bin_proportions(expected)
    act_p = bin_proportions(actual)
    return sum((a - e) * math.log(a / e) for e, a in zip(exp_p, act_p))


def classify_drift(psi_value: float) -> str:
    if psi_value < 0.10:
        return "stable"
    if psi_value < 0.25:
        return "moderate_drift"
    return "significant_drift"
