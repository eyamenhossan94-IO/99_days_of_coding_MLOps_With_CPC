"""Pure-Python K-Means clustering with deterministic seeding."""

from __future__ import annotations

import random
from typing import Sequence


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


class KMeans:
    """K-Means clustering minimizing within-cluster squared Euclidean distance."""

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, seed: int = 42) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.seed = seed
        self.centroids_: list[list[float]] = []
        self.inertia_: float = 0.0

    def fit(self, rows: Sequence[Sequence[float]]) -> "KMeans":
        if len(rows) < self.n_clusters:
            raise ValueError("Number of samples must be >= n_clusters.")
        rng = random.Random(self.seed)
        chosen = rng.sample(range(len(rows)), self.n_clusters)
        self.centroids_ = [list(map(float, rows[i])) for i in chosen]
        n_features = len(rows[0])

        for _ in range(self.max_iter):
            clusters: list[list[Sequence[float]]] = [[] for _ in range(self.n_clusters)]
            for row in rows:
                idx = min(range(self.n_clusters), key=lambda c: _sq_dist(row, self.centroids_[c]))
                clusters[idx].append(row)

            new_centroids: list[list[float]] = []
            for c_idx, members in enumerate(clusters):
                if not members:
                    new_centroids.append(list(self.centroids_[c_idx]))
                else:
                    new_centroids.append([
                        sum(m[j] for m in members) / len(members)
                        for j in range(n_features)
                    ])

            if new_centroids == self.centroids_:
                break
            self.centroids_ = new_centroids

        self.inertia_ = sum(
            min(_sq_dist(row, c) for c in self.centroids_)
            for row in rows
        )
        return self

    def predict(self, rows: Sequence[Sequence[float]]) -> list[int]:
        return [
            min(range(self.n_clusters), key=lambda c: _sq_dist(row, self.centroids_[c]))
            for row in rows
        ]
