"""Canonical dataset fingerprinting and version manifest utilities."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence


def compute_dataset_fingerprint(records: Sequence[Mapping[str, Any]]) -> str:
    canonical = json.dumps(list(records), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def create_dataset_manifest(
    name: str,
    records: Sequence[Mapping[str, Any]],
    parent_version: str | None = None,
) -> dict[str, Any]:
    fingerprint = compute_dataset_fingerprint(records)
    columns = sorted({key for row in records for key in row.keys()})
    return {
        "name": name,
        "version": fingerprint[:12],
        "sha256": fingerprint,
        "row_count": len(records),
        "columns": columns,
        "parent_version": parent_version,
    }
