"""Bounded LRU + TTL prediction cache for serving endpoints."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from typing import Any, Mapping


class PredictionCache:
    """In-memory LRU prediction cache with TTL expiration."""

    def __init__(self, max_size: int = 128, ttl_seconds: float = 300.0) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1.")
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    @staticmethod
    def make_key(model_version: str, features: Mapping[str, Any]) -> str:
        payload = json.dumps({"v": model_version, "f": features}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str, now: float) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, created_at = entry
        if (now - created_at) > self.ttl_seconds:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value

    def set(self, key: str, value: Any, now: float) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, now)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)
