"""Gini impurity, Shannon entropy, and best-split search."""

from __future__ import annotations

from collections import Counter
import math
from typing import Sequence


def gini_impurity(labels: Sequence[int | str]) -> float:
    if not labels:
        return 0.0
    total = len(labels)
    return 1.0 - sum((count / total) ** 2 for count in Counter(labels).values())


def shannon_entropy(labels: Sequence[int | str]) -> float:
    if not labels:
        return 0.0
    total = len(labels)
    return -sum(
        (count / total) * math.log2(count / total)
        for count in Counter(labels).values()
        if count > 0
    )


def find_best_split(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int | str],
    criterion: str = "gini",
) -> tuple[int | None, float | None, float]:
    impurity_fn = gini_impurity if criterion == "gini" else shannon_entropy
    base_impurity = impurity_fn(labels)
    best_gain = 0.0
    best_col: int | None = None
    best_thresh: float | None = None
    n = len(rows)

    for col in range(len(rows[0])):
        thresholds = sorted({row[col] for row in rows})
        for thresh in thresholds:
            left_y = [y for r, y in zip(rows, labels) if r[col] <= thresh]
            right_y = [y for r, y in zip(rows, labels) if r[col] > thresh]
            if not left_y or not right_y:
                continue
            weighted = (len(left_y) / n) * impurity_fn(left_y) + (len(right_y) / n) * impurity_fn(right_y)
            gain = base_impurity - weighted
            if gain > best_gain:
                best_gain = gain
                best_col = col
                best_thresh = thresh
    return best_col, best_thresh, best_gain
