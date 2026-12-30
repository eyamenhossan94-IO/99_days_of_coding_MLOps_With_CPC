"""Model registry managing version lifecycle stages and rollbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


VALID_STAGES = ("None", "Staging", "Production", "Archived")


@dataclass
class ModelVersion:
    name: str
    version: int
    run_id: str
    metrics: dict[str, float] = field(default_factory=dict)
    stage: str = "None"
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """In-memory model registry enforcing single active Production version."""

    def __init__(self) -> None:
        self._versions: dict[str, list[ModelVersion]] = {}

    def register(
        self,
        name: str,
        run_id: str,
        metrics: dict[str, float] | None = None,
    ) -> ModelVersion:
        versions = self._versions.setdefault(name, [])
        mv = ModelVersion(
            name=name,
            version=len(versions) + 1,
            run_id=run_id,
            metrics=dict(metrics or {}),
        )
        versions.append(mv)
        return mv

    def transition_stage(self, name: str, version: int, stage: str) -> ModelVersion:
        if stage not in VALID_STAGES:
            raise ValueError(f"Unsupported stage '{stage}'.")
        versions = self._versions.get(name, [])
        target = next((v for v in versions if v.version == version), None)
        if target is None:
            raise KeyError(f"Model '{name}' version {version} not found.")
        if stage == "Production":
            for v in versions:
                if v.stage == "Production" and v.version != version:
                    v.stage = "Archived"
        target.stage = stage
        return target

    def get_production(self, name: str) -> ModelVersion | None:
        return next(
            (v for v in self._versions.get(name, []) if v.stage == "Production"),
            None,
        )
