"""First principal component projection via covariance power iteration."""

from __future__ import annotations

import math
from typing import Sequence


def _matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def _norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


class FirstPrincipalComponent:
    """Center features and project onto the dominant direction of variance."""

    def __init__(self, n_iter: int = 100) -> None:
        self.n_iter = n_iter
        self.mean_: list[float] = []
        self.component_: list[float] = []
        self.explained_variance_ratio_: float = 0.0

    def fit(self, rows: Sequence[Sequence[float]]) -> "FirstPrincipalComponent":
        n = len(rows)
        d = len(rows[0])
        self.mean_ = [sum(row[j] for row in rows) / n for j in range(d)]
        centered = [[row[j] - self.mean_[j] for j in range(d)] for row in rows]

        cov = [[0.0] * d for _ in range(d)]
        for row in centered:
            for i in range(d):
                for j in range(d):
                    cov[i][j] += row[i] * row[j]
        for i in range(d):
            for j in range(d):
                cov[i][j] /= max(1, n - 1)

        vec = [1.0 / math.sqrt(d)] * d
        for _ in range(self.n_iter):
            nxt = _matvec(cov, vec)
            length = _norm(nxt)
            if length == 0.0:
                break
            vec = [v / length for v in nxt]

        self.component_ = vec
        total_var = sum(cov[i][i] for i in range(d))
        eig_val = sum(vec[i] * _matvec(cov, vec)[i] for i in range(d))
        self.explained_variance_ratio_ = (eig_val / total_var) if total_var > 0 else 0.0
        return self

    def transform(self, rows: Sequence[Sequence[float]]) -> list[float]:
        return [
            sum((row[j] - self.mean_[j]) * self.component_[j] for j in range(len(self.mean_)))
            for row in rows
        ]
