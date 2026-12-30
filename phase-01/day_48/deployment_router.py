"""Deterministic canary and shadow traffic router for model rollouts."""

from __future__ import annotations

import hashlib


class DeploymentRouter:
    """Route request keys consistently between baseline and canary models."""

    def __init__(
        self,
        baseline_model: str,
        canary_model: str,
        canary_percent: int = 10,
        shadow_enabled: bool = False,
    ) -> None:
        if not 0 <= canary_percent <= 100:
            raise ValueError("canary_percent must be between 0 and 100.")
        self.baseline_model = baseline_model
        self.canary_model = canary_model
        self.canary_percent = canary_percent
        self.shadow_enabled = shadow_enabled

    def route(self, request_key: str) -> dict[str, object]:
        digest = hashlib.sha256(request_key.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 100
        use_canary = bucket < self.canary_percent
        primary = self.canary_model if use_canary else self.baseline_model
        shadow = self.canary_model if (self.shadow_enabled and not use_canary) else None
        return {"primary": primary, "shadow": shadow, "bucket": bucket}
