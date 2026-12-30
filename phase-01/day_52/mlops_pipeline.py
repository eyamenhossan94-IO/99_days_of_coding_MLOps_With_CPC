"""Self-contained end-to-end mini MLOps training, gating, and packaging pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class MiniMLOpsPipeline:
    """Train, validate, gate, and package a standardized binary classifier."""

    def __init__(self, feature_names: Sequence[str], min_accuracy: float = 0.8) -> None:
        self.feature_names = list(feature_names)
        self.min_accuracy = min_accuracy
        self.means_: list[float] = []
        self.stds_: list[float] = []
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def _extract(self, records: Sequence[dict[str, Any]]) -> list[list[float]]:
        matrix: list[list[float]] = []
        for idx, row in enumerate(records):
            vec: list[float] = []
            for col in self.feature_names:
                if col not in row or not isinstance(row[col], (int, float)) or isinstance(row[col], bool):
                    raise ValueError(f"Record {idx} has invalid or missing feature '{col}'.")
                vec.append(float(row[col]))
            matrix.append(vec)
        return matrix

    def run(
        self,
        train_records: Sequence[dict[str, Any]],
        train_labels: Sequence[int],
        eval_records: Sequence[dict[str, Any]],
        eval_labels: Sequence[int],
    ) -> dict[str, Any]:
        x_train_raw = self._extract(train_records)
        x_eval_raw = self._extract(eval_records)
        n_features = len(self.feature_names)

        self.means_ = [sum(r[j] for r in x_train_raw) / len(x_train_raw) for j in range(n_features)]
        self.stds_ = []
        for j in range(n_features):
            var = sum((r[j] - self.means_[j]) ** 2 for r in x_train_raw) / len(x_train_raw)
            std = math.sqrt(var)
            self.stds_.append(std if std > 0 else 1.0)

        x_train = [
            [(r[j] - self.means_[j]) / self.stds_[j] for j in range(n_features)]
            for r in x_train_raw
        ]
        self.weights_ = [0.0] * n_features
        self.bias_ = 0.0

        for _ in range(800):
            gw = [0.0] * n_features
            gb = 0.0
            for r, y in zip(x_train, train_labels):
                err = _sigmoid(sum(w * v for w, v in zip(self.weights_, r)) + self.bias_) - y
                gb += err
                for j in range(n_features):
                    gw[j] += err * r[j]
            step = 0.2 / len(x_train)
            self.bias_ -= step * gb
            for j in range(n_features):
                self.weights_[j] -= step * gw[j]

        preds = self.predict(eval_records)
        accuracy = sum(1 for p, y in zip(preds, eval_labels) if p == y) / len(eval_labels)
        fingerprint = hashlib.sha256(
            json.dumps(list(train_records), sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]

        return {
            "promoted": accuracy >= self.min_accuracy,
            "eval_accuracy": accuracy,
            "dataset_version": fingerprint,
            "features": list(self.feature_names),
        }

    def predict(self, records: Sequence[dict[str, Any]]) -> list[int]:
        raw = self._extract(records)
        n_features = len(self.feature_names)
        preds: list[int] = []
        for r in raw:
            scaled = [(r[j] - self.means_[j]) / self.stds_[j] for j in range(n_features)]
            prob = _sigmoid(sum(w * v for w, v in zip(self.weights_, scaled)) + self.bias_)
            preds.append(1 if prob >= 0.5 else 0)
        return preds
