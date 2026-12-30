"""Variance-threshold and correlation-based feature selection helpers."""

from __future__ import annotations

import math
from typing import Sequence


def pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have equal length >= 2.")
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    var_x = sum((a - mean_x) ** 2 for a in x)
    var_y = sum((b - mean_y) ** 2 for b in y)
    denom = math.sqrt(var_x * var_y)
    return cov / denom if denom > 0.0 else 0.0


class VarianceSelector:
    """Keep only features whose training variance exceeds a threshold."""

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold
        self.keep_indices_: list[int] = []

    def fit(self, rows: Sequence[Sequence[float]]) -> "VarianceSelector":
        if not rows:
            raise ValueError("Cannot fit VarianceSelector on empty rows.")
        num_cols = len(rows[0])
        self.keep_indices_ = []
        for col in range(num_cols):
            vals = [float(r[col]) for r in rows]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            if var > self.threshold:
                self.keep_indices_.append(col)
        return self

    def transform(self, rows: Sequence[Sequence[float]]) -> list[list[float]]:
        return [[float(row[idx]) for idx in self.keep_indices_] for row in rows]


def find_redundant_columns(
    rows: Sequence[Sequence[float]],
    max_abs_corr: float = 0.95,
) -> list[int]:
    if not rows:
        return []
    num_cols = len(rows[0])
    columns = [[float(row[c]) for row in rows] for c in range(num_cols)]
    dropped: set[int] = set()
    for i in range(num_cols):
        if i in dropped:
            continue
        for j in range(i + 1, num_cols):
            if j in dropped:
                continue
            if abs(pearson_correlation(columns[i], columns[j])) >= max_abs_corr:
                dropped.add(j)
    return sorted(dropped)
