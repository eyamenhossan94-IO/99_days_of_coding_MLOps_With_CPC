"""Minimal file-backed experiment tracker for parameters and metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class ExperimentRun:
    run_id: str
    experiment_name: str
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)


class ExperimentTracker:
    """Store and query ML experiment runs in a JSON file."""

    def __init__(self, store_path: str | Path) -> None:
        self.store_path = Path(store_path)
        self._runs: list[ExperimentRun] = []
        if self.store_path.exists():
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            self._runs = [ExperimentRun(**item) for item in raw]

    def log_run(self, run: ExperimentRun) -> None:
        self._runs.append(run)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps([asdict(r) for r in self._runs], indent=2),
            encoding="utf-8",
        )

    def best_run(self, metric: str, maximize: bool = True) -> ExperimentRun | None:
        eligible = [r for r in self._runs if metric in r.metrics]
        if not eligible:
            return None
        return (max if maximize else min)(eligible, key=lambda r: r.metrics[metric])
