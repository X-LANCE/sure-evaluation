"""Shared conversion logic for the CV-Bench 2D and 3D profiles."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .convert_utils import (
    ConversionError,
    ImageStore,
    iter_parquet_rows,
    source_report,
    write_jsonl,
    write_report,
)

_ANSWER_RE = re.compile(r"^\s*\(([A-Z])\)\s*$")


def convert_cvbench(
    *,
    input_files: Iterable[str | Path],
    output_dir: str | Path,
    dimension: str,
    conversion_id: str,
) -> dict[str, Any]:
    """Convert one CV-Bench dimension into canonical vision JSONL."""

    if dimension not in {"2D", "3D"}:
        raise ConversionError(f"unsupported CV-Bench dimension: {dimension!r}")
    files = [Path(path).expanduser().resolve() for path in input_files]
    if not files:
        raise ConversionError("CV-Bench conversion requires at least one input file")
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    source_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    answer_counts: Counter[str] = Counter()

    for path, row_index, row in iter_parquet_rows(files):
        row_type = _required_string(row, "type", path, row_index)
        if row_type != dimension:
            raise ConversionError(
                f"{path}:{row_index}: expected CV-Bench type {dimension}, got {row_type!r}"
            )
        raw_idx = row.get("idx")
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
            raise ConversionError(f"{path}:{row_index}: CV-Bench idx must be an integer")
        sample_id = f"cvbench-{dimension.lower()}-{raw_idx:04d}"
        if sample_id in seen_ids:
            raise ConversionError(f"duplicate CV-Bench sample id: {sample_id}")
        seen_ids.add(sample_id)

        choices = _choices(row.get("choices"), path, row_index)
        answer = _parse_answer(row.get("answer"), path, row_index)
        if ord(answer) - ord("A") >= len(choices):
            raise ConversionError(
                f"{path}:{row_index}: answer {answer} exceeds {len(choices)} choices"
            )
        image_path = store.store(row.get("image"), label=f"{path}:{row_index}")
        task = _required_string(row, "task", path, row_index)
        source = _required_string(row, "source", path, row_index)
        source_counts[source] += 1
        task_counts[task] += 1
        answer_counts[answer] += 1
        samples.append(
            {
                "sample_id": sample_id,
                "dataset": f"CV-Bench-{dimension}",
                "split": "test",
                "question": _required_string(row, "question", path, row_index),
                "images": [{"path": image_path, "role": "image"}],
                "choices": choices,
                "answer": answer,
                "task_type": "multiple_choice",
                "prompt": _optional_string(row.get("prompt")),
                "metadata": {
                    "benchmark_family": "Vision-Centric",
                    "dimension": dimension,
                    "task": task,
                    "source": source,
                    "source_dataset": _optional_string(row.get("source_dataset")),
                    "source_filename": _optional_string(row.get("source_filename")),
                    "filename": _optional_string(row.get("filename")),
                    "target_class": row.get("target_class"),
                    "target_size": row.get("target_size"),
                    "bbox": row.get("bbox"),
                    "source_idx": raw_idx,
                    "source_file": str(path),
                    "source_row_index": row_index,
                },
            }
        )

    if not samples:
        raise ConversionError(f"CV-Bench {dimension} input contains no rows")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    report = {
        "conversion_id": conversion_id,
        "version": "v1",
        "source_dataset": "nyu-visionx/CV-Bench",
        "config": dimension,
        "split": "test",
        "dimension": dimension,
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
        "source_counts": dict(sorted(source_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "answer_letter_counts": dict(sorted(answer_counts.items())),
        "image_references": store.reference_count,
        "image_count": store.image_count,
        "deduplicated_images": store.reference_count - store.image_count,
        "output": {"samples": "samples.jsonl"},
    }
    write_report(output / "conversion_report.json", report)
    return report


def _choices(value: Any, path: Path, row_index: int) -> list[str]:
    if not isinstance(value, list) or len(value) < 2:
        raise ConversionError(f"{path}:{row_index}: CV-Bench choices must have at least two items")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConversionError(f"{path}:{row_index}: CV-Bench choices must be nonempty strings")
    return value


def _parse_answer(value: Any, path: Path, row_index: int) -> str:
    if not isinstance(value, str):
        raise ConversionError(f"{path}:{row_index}: CV-Bench answer must be a string")
    match = _ANSWER_RE.fullmatch(value)
    if match is None:
        raise ConversionError(f"{path}:{row_index}: invalid CV-Bench answer {value!r}")
    return match.group(1)


def _required_string(row: dict[str, Any], field: str, path: Path, row_index: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConversionError(f"{path}:{row_index}: {field} must be a nonempty string")
    return value


def _optional_string(value: Any) -> str:
    return value if isinstance(value, str) else ""
