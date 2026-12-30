"""Deterministic K-Fold and Stratified K-Fold index generators."""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Sequence


def kfold_indices(
    n_samples: int,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    if n_splits < 2 or n_splits > n_samples:
        raise ValueError("n_splits must be between 2 and n_samples.")
    indices = list(range(n_samples))
    if shuffle:
        random.Random(seed).shuffle(indices)

    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for pos, idx in enumerate(indices):
        folds[pos % n_splits].append(idx)

    splits: list[tuple[list[int], list[int]]] = []
    for fold_idx in range(n_splits):
        val = folds[fold_idx]
        train = [idx for i, f in enumerate(folds) if i != fold_idx for idx in f]
        splits.append((train, val))
    return splits


def stratified_kfold_indices(
    labels: Sequence[int | str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    by_class: dict[int | str, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_class[label].append(idx)

    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for class_indices in by_class.values():
        if len(class_indices) < n_splits:
            raise ValueError("Every class must have at least n_splits samples.")
        shuffled = list(class_indices)
        rng.shuffle(shuffled)
        for pos, idx in enumerate(shuffled):
            folds[pos % n_splits].append(idx)

    return [
        (
            [idx for i, f in enumerate(folds) if i != k for idx in f],
            folds[k],
        )
        for k in range(n_splits)
    ]
