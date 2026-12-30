"""Pure-Python K-Nearest Neighbors classifier and regressor."""

from __future__ import annotations

from collections import Counter
import math
from typing import Sequence


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class KNNModel:
    """K-Nearest Neighbors supporting classification and regression."""

    def __init__(self, k: int = 3, task: str = "classification") -> None:
        if k < 1:
            raise ValueError("k must be >= 1.")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'.")
        self.k = k
        self.task = task
        self.x_train_: list[list[float]] = []
        self.y_train_: list[float | int | str] = []

    def fit(self, rows: Sequence[Sequence[float]], targets: Sequence[float | int | str]) -> "KNNModel":
        if len(rows) < self.k or len(rows) != len(targets):
            raise ValueError("Training set size must be >= k and match targets.")
        self.x_train_ = [list(map(float, r)) for r in rows]
        self.y_train_ = list(targets)
        return self

    def predict(self, rows: Sequence[Sequence[float]]) -> list[float | int | str]:
        preds: list[float | int | str] = []
        for row in rows:
            dists = sorted(
                ((euclidean_distance(row, xt), yt) for xt, yt in zip(self.x_train_, self.y_train_)),
                key=lambda pair: pair[0],
            )
            nearest = [label for _, label in dists[: self.k]]
            if self.task == "classification":
                preds.append(Counter(nearest).most_common(1)[0][0])
            else:
                preds.append(sum(float(v) for v in nearest) / len(nearest))
        return preds
