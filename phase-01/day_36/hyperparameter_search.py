"""Grid search and random search hyperparameter optimization runners."""

from __future__ import annotations

import itertools
import random
from typing import Any, Callable, Mapping, Sequence


def expand_param_grid(param_grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    if not param_grid:
        return [{}]
    keys = list(param_grid.keys())
    values = [list(param_grid[k]) for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def grid_search(
    param_grid: Mapping[str, Sequence[Any]],
    score_fn: Callable[[dict[str, Any]], float],
) -> tuple[dict[str, Any], float, list[tuple[dict[str, Any], float]]]:
    candidates = expand_param_grid(param_grid)
    results = [(params, float(score_fn(params))) for params in candidates]
    best_params, best_score = max(results, key=lambda item: item[1])
    return best_params, best_score, results


def random_search(
    param_space: Mapping[str, Sequence[Any]],
    score_fn: Callable[[dict[str, Any]], float],
    n_iter: int = 5,
    seed: int = 42,
) -> tuple[dict[str, Any], float]:
    rng = random.Random(seed)
    all_combos = expand_param_grid(param_space)
    sample = rng.sample(all_combos, min(n_iter, len(all_combos)))
    best_params: dict[str, Any] = {}
    best_score = float("-inf")
    for params in sample:
        score = float(score_fn(params))
        if score > best_score:
            best_score = score
            best_params = params
    return best_params, best_score
