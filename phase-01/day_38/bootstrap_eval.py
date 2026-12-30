"""Bootstrap confidence intervals for evaluation metrics."""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence


def bootstrap_metric_ci(
    y_true: Sequence[float | int],
    y_pred: Sequence[float | int],
    metric_fn: Callable[[Sequence[float | int], Sequence[float | int]], float],
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length.")
    rng = random.Random(seed)
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_true = [y_true[i] for i in indices]
        sample_pred = [y_pred[i] for i in indices]
        scores.append(float(metric_fn(sample_true, sample_pred)))

    scores.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, math.floor(alpha * (len(scores) - 1)))
    hi_idx = min(len(scores) - 1, math.ceil((1.0 - alpha) * (len(scores) - 1)))
    mean_score = sum(scores) / len(scores)
    return mean_score, scores[lo_idx], scores[hi_idx]
