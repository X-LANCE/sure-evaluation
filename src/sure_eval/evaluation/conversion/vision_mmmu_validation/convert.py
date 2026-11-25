"""Convert all MMMU validation subject shards."""

from __future__ import annotations

import argparse
import ast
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

CONVERSION_ID = "conversion/vision_mmmu_validation"
IMAGE_FIELDS = tuple(f"image_{index}" for index in range(1, 8))


def convert_mmmu(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    files = [Path(path).expanduser().resolve() for path in input_files]
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    subject_counts: dict[str, int] = {}
    for path, row_index, row in iter_parquet_rows(files):
        source_id = _required_string(row, "id", path, row_index)
        if source_id in seen_ids:
            raise ConversionError(f"duplicate MMMU id: {source_id}")
        seen_ids.add(source_id)
        subject = path.parent.name
        subject_counts[subject] = subject_counts.get(subject, 0) + 1
        question_type = _required_string(row, "question_type", path, row_index)
        if question_type not in {"multiple-choice", "open"}:
            raise ConversionError(f"{path}:{row_index}: unsupported MMMU question_type {question_type!r}")
        choices = _parse_options(row.get("options"), path, row_index)
        task_type = "multiple_choice" if question_type == "multiple-choice" else "free_form"
        if task_type == "multiple_choice" and not choices:
            raise ConversionError(f"{path}:{row_index}: multiple-choice MMMU row has no options")
        images = []
        for image_field in IMAGE_FIELDS:
            image = row.get(image_field)
            if image is None:
                continue
            image_path = store.store(image, label=f"{path}:{row_index}:{image_field}")
            images.append({"path": image_path, "role": image_field})
        if not images:
            raise ConversionError(f"{path}:{row_index}: MMMU row has no images")
        answer = _required_string(row, "answer", path, row_index)
        sample = {
                "sample_id": f"mmmu-{source_id}",
                "dataset": "MMMU",
                "split": "validation",
                "question": _required_string(row, "question", path, row_index),
                "images": images,
                "answer": answer,
                "task_type": task_type,
                "metadata": {
                    "subject": subject,
                    "subfield": row.get("subfield", ""),
                    "question_type": question_type,
                    "topic_difficulty": row.get("topic_difficulty", ""),
                    "source_id": source_id,
                    "image_slots": [item["role"] for item in images],
                    "source_file": str(path),
                    "source_row_index": row_index,
                },
            }
        if choices:
            sample["choices"] = choices
        samples.append(sample)
    if len(subject_counts) != 30:
        raise ConversionError(f"MMMU validation expected 30 subjects, got {len(subject_counts)}")
    if any(count != 30 for count in subject_counts.values()):
        raise ConversionError(f"MMMU validation subjects must have 30 rows: {subject_counts}")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    report = {
        "conversion_id": CONVERSION_ID,
        "version": "v1",
        "source_dataset": "MMMU/MMMU",
        "configs": sorted(subject_counts),
        "split": "validation",
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
        "subject_counts": dict(sorted(subject_counts.items())),
        "image_references": store.reference_count,
        "image_count": store.image_count,
        "deduplicated_images": store.reference_count - store.image_count,
        "output": {"samples": "samples.jsonl"},
    }
    write_report(output / "conversion_report.json", report)
    return report


def _parse_options(value: Any, path: Path, row_index: int) -> list[str]:
    if value in (None, "", "[]"):
        return []
    if not isinstance(value, str):
        raise ConversionError(f"{path}:{row_index}: MMMU options must be a string")
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ConversionError(f"{path}:{row_index}: invalid MMMU options literal") from exc
    if not isinstance(parsed, list) or any(not isinstance(item, str) for item in parsed):
        raise ConversionError(f"{path}:{row_index}: MMMU options must parse to a string list")
    return parsed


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
    convert_mmmu(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
