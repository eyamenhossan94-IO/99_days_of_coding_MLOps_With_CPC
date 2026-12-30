"""IQR and Z-score outlier detection and clipping utilities."""

from __future__ import annotations

import math
from typing import Sequence


def percentile(sorted_values: Sequence[float], p: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if not 0.0 <= p <= 100.0:
        raise ValueError("Percentile must be between 0 and 100.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = (p / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    weight = idx - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def iqr_bounds(values: Sequence[float], factor: float = 1.5) -> tuple[float, float]:
    if len(values) < 4:
        raise ValueError("At least 4 values are needed to estimate IQR bounds.")
    ordered = sorted(float(v) for v in values)
    q1 = percentile(ordered, 25.0)
    q3 = percentile(ordered, 75.0)
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def zscore_outlier_indices(values: Sequence[float], threshold: float = 3.0) -> list[int]:
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(variance)
    if std == 0.0:
        return []
    return [i for i, v in enumerate(values) if abs((v - mean) / std) > threshold]


def clip_to_bounds(values: Sequence[float], lower: float, upper: float) -> list[float]:
    if lower > upper:
        raise ValueError("lower bound cannot exceed upper bound.")
    return [min(upper, max(lower, float(v))) for v in values]
