"""Minimal online/offline feature store with TTL freshness validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FeatureRecord:
    entity_id: str
    features: dict[str, Any]
    updated_at: float


class FeatureStore:
    """Store entity feature snapshots and serve fresh online lookups."""

    def __init__(self, ttl_seconds: float | None = None) -> None:
        self.ttl_seconds = ttl_seconds
        self._online: dict[str, FeatureRecord] = {}
        self._history: list[FeatureRecord] = []

    def materialize(self, entity_id: str, features: dict[str, Any], timestamp: float) -> None:
        record = FeatureRecord(entity_id=entity_id, features=dict(features), updated_at=timestamp)
        self._history.append(record)
        existing = self._online.get(entity_id)
        if existing is None or timestamp >= existing.updated_at:
            self._online[entity_id] = record

    def get_online_features(self, entity_id: str, now: float) -> dict[str, Any] | None:
        record = self._online.get(entity_id)
        if record is None:
            return None
        if self.ttl_seconds is not None and (now - record.updated_at) > self.ttl_seconds:
            return None
        return dict(record.features)

    def get_historical_features(self, entity_id: str, as_of: float) -> dict[str, Any] | None:
        eligible = [
            r for r in self._history
            if r.entity_id == entity_id and r.updated_at <= as_of
        ]
        if not eligible:
            return None
        latest = max(eligible, key=lambda r: r.updated_at)
        return dict(latest.features)
