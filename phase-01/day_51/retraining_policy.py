"""Rule-based automated model retraining trigger policy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrainingPolicy:
    max_psi: float = 0.25
    min_metric: float = 0.80
    max_age_days: int = 30
    cooldown_days: int = 3

    def evaluate(
        self,
        psi: float,
        live_metric: float,
        model_age_days: int,
        days_since_last_attempt: int,
    ) -> dict[str, object]:
        if days_since_last_attempt < self.cooldown_days:
            return {"should_retrain": False, "reasons": ["cooldown_active"]}

        reasons: list[str] = []
        if psi >= self.max_psi:
            reasons.append(f"psi_exceeded:{psi:.3f}")
        if live_metric < self.min_metric:
            reasons.append(f"metric_below_sla:{live_metric:.3f}")
        if model_age_days >= self.max_age_days:
            reasons.append(f"model_stale:{model_age_days}d")

        return {"should_retrain": len(reasons) > 0, "reasons": reasons}
