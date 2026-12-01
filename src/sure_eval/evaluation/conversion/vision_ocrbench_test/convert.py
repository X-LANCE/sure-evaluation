"""Convert OCRBench test Parquet to the canonical vision contract."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from sure_eval.evaluation.conversion.vision_common import (
    ConversionError,
    ImageStore,
    iter_parquet_rows,
    source_report,
    write_jsonl,
    write_report,
)

CONVERSION_ID = "conversion/vision_ocrbench_test"


def convert_ocrbench(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    files = [Path(path).expanduser().resolve() for path in input_files]
    if not files:
        raise ConversionError("OCRBench conversion requires at least one input file")
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    samples: list[dict[str, Any]] = []
    dataset_counts: Counter[str] = Counter()
    question_type_counts: Counter[str] = Counter()
    reference_count_distribution: Counter[str] = Counter()

    for path, row_index, row in iter_parquet_rows(files):
        dataset = _required_string(row, "dataset", path, row_index)
        question_type = _required_string(row, "question_type", path, row_index)
        question = _required_string(row, "question", path, row_index)
        references = _references(row.get("answer"), path, row_index)
        image_path = store.store(row.get("image"), label=f"{path}:{row_index}:image")
        sample_id = f"ocrbench-test-{row_index:04d}"
        dataset_counts[dataset] += 1
        question_type_counts[question_type] += 1
        reference_count_distribution[str(len(references))] += 1
        samples.append(
            {
                "sample_id": sample_id,
                "dataset": "OCRBench",
                "split": "test",
                "question": question,
                "images": [{"path": image_path, "role": "image"}],
                "answer": references[0],
                "task_type": "free_form",
                "metadata": {
                    "benchmark_family": "OCR & Chart",
                    "source_dataset": dataset,
                    "question_type": question_type,
                    "reference_answers": references,
                    "reference_count": len(references),
                    "source_file": str(path),
                    "source_row_index": row_index,
                },
            }
        )

    if not samples:
        raise ConversionError("OCRBench input contains no rows")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    report = {
        "conversion_id": CONVERSION_ID,
        "version": "v1",
        "source_dataset": "echo840/OCRBench",
        "config": "default",
        "split": "test",
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "question_type_counts": dict(sorted(question_type_counts.items())),
        "reference_count_distribution": dict(sorted(reference_count_distribution.items())),
        "image_references": store.reference_count,
        "image_count": store.image_count,
        "deduplicated_images": store.reference_count - store.image_count,
        "output": {"samples": "samples.jsonl"},
    }
    write_report(output / "conversion_report.json", report)
    return report


def _references(value: Any, path: Path, row_index: int) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ConversionError(f"{path}:{row_index}: OCRBench answer must be a nonempty list")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConversionError(
            f"{path}:{row_index}: OCRBench references must be nonempty strings"
        )
    return value


def _required_string(row: dict[str, Any], field: str, path: Path, row_index: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConversionError(f"{path}:{row_index}: {field} must be a nonempty string")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    convert_ocrbench(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
