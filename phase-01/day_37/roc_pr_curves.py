"""ROC curve points, trapezoidal ROC-AUC, and threshold optimization."""

from __future__ import annotations

from typing import Sequence


def roc_curve_points(
    y_true: Sequence[int],
    y_scores: Sequence[float],
) -> list[tuple[float, float, float]]:
    if len(y_true) != len(y_scores) or not y_true:
        raise ValueError("y_true and y_scores must be non-empty and equal length.")
    positives = sum(1 for y in y_true if y == 1)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Both positive and negative classes are required.")

    thresholds = sorted(set(y_scores), reverse=True)
    points: list[tuple[float, float, float]] = [(0.0, 0.0, float("inf"))]
    for thresh in thresholds:
        tp = sum(1 for y, s in zip(y_true, y_scores) if s >= thresh and y == 1)
        fp = sum(1 for y, s in zip(y_true, y_scores) if s >= thresh and y == 0)
        points.append((fp / negatives, tp / positives, thresh))
    points.append((1.0, 1.0, float("-inf")))
    return points


def roc_auc_score(y_true: Sequence[int], y_scores: Sequence[float]) -> float:
    pts = roc_curve_points(y_true, y_scores)
    area = 0.0
    for (x0, y0, _), (x1, y1, _) in zip(pts, pts[1:]):
        area += (x1 - x0) * (y0 + y1) * 0.5
    return area


def best_f1_threshold(y_true: Sequence[int], y_scores: Sequence[float]) -> tuple[float, float]:
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in sorted(set(y_scores)):
        tp = sum(1 for y, s in zip(y_true, y_scores) if s >= thresh and y == 1)
        fp = sum(1 for y, s in zip(y_true, y_scores) if s >= thresh and y == 0)
        fn = sum(1 for y, s in zip(y_true, y_scores) if s < thresh and y == 1)
        denom = (2 * tp) + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return best_thresh, best_f1
