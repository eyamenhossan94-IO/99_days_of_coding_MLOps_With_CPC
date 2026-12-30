"""Ridge (L2) and Lasso (L1) gradient-based linear regressors."""

from __future__ import annotations

from typing import Sequence


class RegularizedLinearRegression:
    """Linear regression with configurable L1 or L2 regularization."""

    def __init__(
        self,
        penalty: str = "l2",
        alpha: float = 0.1,
        learning_rate: float = 0.05,
        epochs: int = 1500,
    ) -> None:
        if penalty not in ("l1", "l2"):
            raise ValueError("penalty must be 'l1' or 'l2'.")
        self.penalty = penalty
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def fit(self, rows: Sequence[Sequence[float]], targets: Sequence[float]) -> "RegularizedLinearRegression":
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

            self.bias_ -= self.learning_rate * (2.0 / n_samples) * grad_b
            for j in range(n_features):
                reg_grad = (
                    2.0 * self.alpha * self.weights_[j]
                    if self.penalty == "l2"
                    else self.alpha * (1.0 if self.weights_[j] > 0 else (-1.0 if self.weights_[j] < 0 else 0.0))
                )
                total_grad = (2.0 / n_samples) * grad_w[j] + reg_grad
                self.weights_[j] -= self.learning_rate * total_grad
        return self

    def predict(self, rows: Sequence[Sequence[float]]) -> list[float]:
        return [sum(w * x for w, x in zip(self.weights_, r)) + self.bias_ for r in rows]
