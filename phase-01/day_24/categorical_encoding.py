"""Pure-Python one-hot and ordinal encoders for categorical features."""

from __future__ import annotations

from typing import Sequence


class OneHotEncoder:
    """Encode categorical string features into binary indicator vectors."""

    def __init__(self, handle_unknown: str = "ignore") -> None:
        if handle_unknown not in ("ignore", "error"):
            raise ValueError("handle_unknown must be 'ignore' or 'error'.")
        self.handle_unknown = handle_unknown
        self.categories_: list[list[str]] = []

    def fit(self, rows: Sequence[Sequence[str]]) -> "OneHotEncoder":
        if not rows:
            raise ValueError("Cannot fit OneHotEncoder on empty rows.")
        num_cols = len(rows[0])
        self.categories_ = [
            sorted({str(row[col]) for row in rows})
            for col in range(num_cols)
        ]
        return self

    def transform(self, rows: Sequence[Sequence[str]]) -> list[list[int]]:
        if not self.categories_:
            raise RuntimeError("OneHotEncoder must be fitted before transform.")
        encoded: list[list[int]] = []
        for row in rows:
            if len(row) != len(self.categories_):
                raise ValueError("Feature count mismatch during OneHotEncoder.transform.")
            vector: list[int] = []
            for col, cats in enumerate(self.categories_):
                val = str(row[col])
                if val not in cats and self.handle_unknown == "error":
                    raise ValueError(f"Unknown category '{val}' in column {col}.")
                vector.extend(1 if val == cat else 0 for cat in cats)
            encoded.append(vector)
        return encoded


class OrdinalEncoder:
    """Map ordered categories to integer ranks."""

    def __init__(self, unknown_value: int = -1) -> None:
        self.unknown_value = unknown_value
        self.mappings_: list[dict[str, int]] = []

    def fit(self, orders: Sequence[Sequence[str]]) -> "OrdinalEncoder":
        self.mappings_ = [
            {cat: idx for idx, cat in enumerate(col_order)}
            for col_order in orders
        ]
        return self

    def transform(self, rows: Sequence[Sequence[str]]) -> list[list[int]]:
        if not self.mappings_:
            raise RuntimeError("OrdinalEncoder must be fitted before transform.")
        return [
            [
                self.mappings_[col].get(str(row[col]), self.unknown_value)
                for col in range(len(self.mappings_))
            ]
            for row in rows
        ]
