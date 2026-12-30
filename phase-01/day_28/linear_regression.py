"""Batch gradient-descent Linear Regression in pure Python."""

from __future__ import annotations

from typing import Sequence


class LinearRegressionGD:
    """Fit a linear model y = Xw + b via batch gradient descent."""

    def __init__(self, learning_rate: float = 0.05, epochs: int = 1000) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, rows: Sequence[Sequence[float]], targets: Sequence[float]) -> "LinearRegressionGD":
        if not rows or len(rows) != len(targets):
            raise ValueError("rows and targets must be non-empty and equal length.")
        n_samples = len(rows)
        n_features = len(rows[0])
        self.weights_ = [0.0] * n_features
        self.bias_ = 0.0

        for _ in range(self.epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            for row, y in zip(rows, targets):
                pred = sum(w * x for w, x in zip(self.weights_, row)) + self.bias_
                err = pred - y
                grad_b += err
                for j in range(n_features):
                    grad_w[j] += err * row[j]

            scale = (2.0 / n_samples) * self.learning_rate
            self.bias_ -= scale * grad_b
            for j in range(n_features):
                self.weights_[j] -= scale * grad_w[j]
        return self

    def predict(self, rows: Sequence[Sequence[float]]) -> list[float]:
        return [
            sum(w * x for w, x in zip(self.weights_, row)) + self.bias_
            for row in rows
        ]
