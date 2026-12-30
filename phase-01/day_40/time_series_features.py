"""Leakage-free lag and rolling-window feature generators for time series."""

from __future__ import annotations

from typing import Sequence


def create_lag_features(
    series: Sequence[float],
    lags: Sequence[int],
) -> list[dict[str, float | None]]:
    if any(lag < 1 for lag in lags):
        raise ValueError("All lag offsets must be >= 1.")
    rows: list[dict[str, float | None]] = []
    for idx in range(len(series)):
        record: dict[str, float | None] = {"value": float(series[idx])}
        for lag in lags:
            record[f"lag_{lag}"] = float(series[idx - lag]) if idx >= lag else None
        rows.append(record)
    return rows


def rolling_mean(series: Sequence[float], window: int) -> list[float | None]:
    if window < 1:
        raise ValueError("window must be >= 1.")
    output: list[float | None] = []
    for idx in range(len(series)):
        if idx + 1 < window:
            output.append(None)
        else:
            slice_vals = series[idx + 1 - window : idx + 1]
            output.append(sum(slice_vals) / window)
    return output
