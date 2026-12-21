"""Pure-Python regression and binary classification evaluation metrics."""

from __future__ import annotations

import math
from typing import Sequence


def _validate_pairs(y_true: Sequence[float | int], y_pred: Sequence[float | int]) -> None:
    if len(y_true) == 0:
        raise ValueError("Input sequences cannot be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _validate_pairs(y_true, y_pred)
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _validate_pairs(y_true, y_pred)
    mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)
    return math.sqrt(mse)


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _validate_pairs(y_true, y_pred)
    mean_y = sum(y_true) / len(y_true)
    ss_tot = sum((y - mean_y) ** 2 for y in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - (ss_res / ss_tot)


def confusion_matrix_binary(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, int]:
    _validate_pairs(y_true, y_pred)
    tp = fp = tn = fn = 0
    for actual, pred in zip(y_true, y_pred):
        if actual == 1 and pred == 1:
            tp += 1
        elif actual == 0 and pred == 1:
            fp += 1
        elif actual == 0 and pred == 0:
            tn += 1
        elif actual == 1 and pred == 0:
            fn += 1
        else:
            raise ValueError("Binary labels must be 0 or 1.")
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def classification_report_binary(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, float]:
    cm = confusion_matrix_binary(y_true, y_pred)
    total = cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"]
    accuracy = (cm["tp"] + cm["tn"]) / total
    precision = cm["tp"] / (cm["tp"] + cm["fp"]) if (cm["tp"] + cm["fp"]) > 0 else 0.0
    recall = cm["tp"] / (cm["tp"] + cm["fn"]) if (cm["tp"] + cm["fn"]) > 0 else 0.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
