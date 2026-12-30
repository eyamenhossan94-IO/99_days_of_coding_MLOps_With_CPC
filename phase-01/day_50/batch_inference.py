"""Chunked batch inference runner with per-record error isolation."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence


def iter_chunks(items: Sequence[Any], chunk_size: int) -> Iterable[Sequence[Any]]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def run_batch_inference(
    records: Sequence[Any],
    predict_fn: Callable[[Any], Any],
    chunk_size: int = 50,
) -> dict[str, Any]:
    predictions: list[Any] = []
    failures: list[dict[str, Any]] = []
    global_idx = 0

    for chunk in iter_chunks(records, chunk_size):
        for record in chunk:
            try:
                predictions.append({"index": global_idx, "prediction": predict_fn(record)})
            except Exception as exc:  # noqa: BLE001 - isolate bad rows in batch job
                failures.append({"index": global_idx, "error": str(exc)})
            global_idx += 1

    return {
        "total": len(records),
        "succeeded": len(predictions),
        "failed": len(failures),
        "predictions": predictions,
        "failures": failures,
    }
