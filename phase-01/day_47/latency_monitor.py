"""Inference latency percentile and SLA telemetry aggregator."""

from __future__ import annotations

import math
from typing import Sequence


def percentile_ms(sorted_latencies: Sequence[float], q: float) -> float:
    if not sorted_latencies:
        return 0.0
    idx = (q / 100.0) * (len(sorted_latencies) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_latencies[lo])
    w = idx - lo
    return sorted_latencies[lo] * (1.0 - w) + sorted_latencies[hi] * w


class LatencyMonitor:
    """Record prediction latencies and failure counts to compute SLA stats."""

    def __init__(self) -> None:
        self._latencies_ms: list[float] = []
        self._errors: int = 0

    def record(self, latency_ms: float, success: bool = True) -> None:
        if latency_ms < 0:
            raise ValueError("latency_ms cannot be negative.")
        self._latencies_ms.append(float(latency_ms))
        if not success:
            self._errors += 1

    def summary(self) -> dict[str, float | int]:
        total = len(self._latencies_ms)
        if total == 0:
            return {"count": 0, "error_rate": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        ordered = sorted(self._latencies_ms)
        return {
            "count": total,
            "error_rate": self._errors / total,
            "p50_ms": percentile_ms(ordered, 50.0),
            "p95_ms": percentile_ms(ordered, 95.0),
            "p99_ms": percentile_ms(ordered, 99.0),
        }
