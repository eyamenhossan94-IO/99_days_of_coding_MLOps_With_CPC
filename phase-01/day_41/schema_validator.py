"""Lightweight tabular data contract validator for ML pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ColumnRule:
    name: str
    dtype: type
    required: bool = True
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: tuple[Any, ...] | None = None


def validate_records(
    records: Sequence[Mapping[str, Any]],
    rules: Sequence[ColumnRule],
) -> list[str]:
    errors: list[str] = []
    for row_idx, row in enumerate(records):
        for rule in rules:
            if rule.name not in row or row[rule.name] is None:
                if rule.required:
                    errors.append(f"row {row_idx}: missing required column '{rule.name}'")
                continue
            val = row[rule.name]
            if rule.dtype is float and isinstance(val, int) and not isinstance(val, bool):
                val = float(val)
            elif isinstance(val, bool) and rule.dtype is int:
                errors.append(f"row {row_idx}: '{rule.name}' cannot be bool")
                continue
            elif not isinstance(val, rule.dtype):
                errors.append(f"row {row_idx}: '{rule.name}' expected {rule.dtype.__name__}")
                continue

            if rule.min_value is not None and val < rule.min_value:
                errors.append(f"row {row_idx}: '{rule.name}' below min {rule.min_value}")
            if rule.max_value is not None and val > rule.max_value:
                errors.append(f"row {row_idx}: '{rule.name}' above max {rule.max_value}")
            if rule.allowed_values is not None and val not in rule.allowed_values:
                errors.append(f"row {row_idx}: '{rule.name}' has invalid value '{val}'")
    return errors
