"""Convert DocVQA validation Parquet shards to the vision contract."""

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

CONVERSION_ID = "conversion/vision_docvqa_validation"


def convert_docvqa(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    files = [Path(path).expanduser().resolve() for path in input_files]
    if not files:
        raise ConversionError("DocVQA conversion requires at least one input file")
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    question_type_counts: Counter[str] = Counter()
    reference_count_distribution: Counter[str] = Counter()

    for path, row_index, row in iter_parquet_rows(files):
        question_id = _required_string(row, "questionId", path, row_index)
        if question_id in seen_ids:
            raise ConversionError(f"duplicate DocVQA questionId: {question_id}")
        seen_ids.add(question_id)
        question = _required_string(row, "question", path, row_index)
        references = _references(row.get("answers"), path, row_index)
        question_types = _question_types(row.get("question_types"), path, row_index)
        data_split = _required_string(row, "data_split", path, row_index)
        if data_split != "val":
            raise ConversionError(
                f"{path}:{row_index}: expected DocVQA validation data_split 'val', got {data_split!r}"
            )
        image_path = store.store(row.get("image"), label=f"{path}:{row_index}:image")
        sample_id = f"docvqa-validation-{question_id}"
        for question_type in question_types:
            question_type_counts[question_type] += 1
        reference_count_distribution[str(len(references))] += 1
        samples.append(
            {
                "sample_id": sample_id,
                "dataset": "DocVQA",
                "split": "validation",
                "question": question,
                "images": [{"path": image_path, "role": "document"}],
                "answer": references[0],
                "task_type": "free_form",
                "metadata": {
                    "benchmark_family": "OCR & Chart",
                    "question_types": question_types,
                    "reference_answers": references,
                    "reference_count": len(references),
                    "doc_id": row.get("docId"),
                    "ucsf_document_id": _optional_string(row.get("ucsf_document_id")),
                    "ucsf_document_page_no": _optional_string(
                        row.get("ucsf_document_page_no")
                    ),
                    "data_split": data_split,
                    "source_file": str(path),
                    "source_row_index": row_index,
                },
            }
        )

    if not samples:
        raise ConversionError("DocVQA input contains no rows")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    report = {
        "conversion_id": CONVERSION_ID,
        "version": "v1",
        "source_dataset": "lmms-lab/DocVQA",
        "config": "DocVQA",
        "split": "validation",
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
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
        raise ConversionError(f"{path}:{row_index}: DocVQA answers must be nonempty")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConversionError(f"{path}:{row_index}: DocVQA answers must be nonempty strings")
    return value


def _question_types(value: Any, path: Path, row_index: int) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ConversionError(f"{path}:{row_index}: DocVQA question_types must be nonempty")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConversionError(
            f"{path}:{row_index}: DocVQA question_types must be nonempty strings"
        )
    return value


def _required_string(row: dict[str, Any], field: str, path: Path, row_index: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ConversionError(f"{path}:{row_index}: {field} must be a nonempty string")
    return value


def _optional_string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    convert_docvqa(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
