"""Leakage-free preprocessing utilities for tabular ML workflows."""

from __future__ import annotations

import math
import random
from typing import Sequence


def train_test_split(
    rows: Sequence[Sequence[float | None]],
    targets: Sequence[float],
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """Deterministically split features and targets into train and test subsets."""
    if len(rows) != len(targets):
        raise ValueError("rows and targets must have the same length.")
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be strictly between 0 and 1.")
    if len(rows) < 2:
        raise ValueError("At least 2 samples are required to split.")

    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)

    test_count = max(1, min(len(rows) - 1, round(len(rows) * test_ratio)))
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    x_train = [list(rows[i]) for i in train_idx]
    x_test = [list(rows[i]) for i in test_idx]
    y_train = [targets[i] for i in train_idx]
    y_test = [targets[i] for i in test_idx]
    return x_train, x_test, y_train, y_test


class MeanImputer:
    """Replace missing (None or NaN) feature values with training-column means."""

    def __init__(self) -> None:
        self.means_: list[float] = []

    def fit(self, rows: Sequence[Sequence[float | None]]) -> "MeanImputer":
        if not rows:
            raise ValueError("Cannot fit MeanImputer on empty rows.")
        num_cols = len(rows[0])
        means: list[float] = []
        for col in range(num_cols):
            valid = [
                float(row[col])
                for row in rows
                if row[col] is not None and not math.isnan(float(row[col]))
            ]
            means.append(sum(valid) / len(valid) if valid else 0.0)
        self.means_ = means
        return self

    def transform(self, rows: Sequence[Sequence[float | None]]) -> list[list[float]]:
        if not self.means_:
            raise RuntimeError("MeanImputer must be fitted before transform.")
        output: list[list[float]] = []
        for row in rows:
            if len(row) != len(self.means_):
                raise ValueError("Feature count mismatch during MeanImputer.transform.")
            output.append([
                self.means_[col]
                if row[col] is None or math.isnan(float(row[col]))
                else float(row[col])
                for col in range(len(self.means_))
            ])
        return output


class StandardScaler:
    """Standardize numerical features to zero mean and unit variance."""

    def __init__(self) -> None:
        self.means_: list[float] = []
        self.stds_: list[float] = []

    def fit(self, rows: Sequence[Sequence[float]]) -> "StandardScaler":
        if not rows:
            raise ValueError("Cannot fit StandardScaler on empty rows.")
        num_cols = len(rows[0])
        self.means_ = []
        self.stds_ = []
        for col in range(num_cols):
            values = [float(row[col]) for row in rows]
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            std = math.sqrt(variance)
            self.means_.append(mean)
            self.stds_.append(std if std > 0.0 else 1.0)
        return self

    def transform(self, rows: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.means_:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        return [
            [
                (float(row[col]) - self.means_[col]) / self.stds_[col]
                for col in range(len(self.means_))
            ]
            for row in rows
        ]
