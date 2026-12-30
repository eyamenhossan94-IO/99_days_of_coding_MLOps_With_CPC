"""Binary Logistic Regression with numerically stable sigmoid."""

from __future__ import annotations

import math
from typing import Sequence


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


class LogisticRegressionGD:
    """Binary logistic classifier trained with gradient descent."""

    def __init__(self, learning_rate: float = 0.2, epochs: int = 1200) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, rows: Sequence[Sequence[float]], labels: Sequence[int]) -> "LogisticRegressionGD":
        n_samples = len(rows)
        n_features = len(rows[0])
        self.weights_ = [0.0] * n_features
        self.bias_ = 0.0

        for _ in range(self.epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            for row, y in zip(rows, labels):
                z = sum(w * x for w, x in zip(self.weights_, row)) + self.bias_
                err = sigmoid(z) - y
                grad_b += err
                for j in range(n_features):
                    grad_w[j] += err * row[j]

            step = self.learning_rate / n_samples
            self.bias_ -= step * grad_b
            for j in range(n_features):
                self.weights_[j] -= step * grad_w[j]
        return self

    def predict_proba(self, rows: Sequence[Sequence[float]]) -> list[float]:
        return [
            sigmoid(sum(w * x for w, x in zip(self.weights_, r)) + self.bias_)
            for r in rows
        ]

    def predict(self, rows: Sequence[Sequence[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(rows)]
