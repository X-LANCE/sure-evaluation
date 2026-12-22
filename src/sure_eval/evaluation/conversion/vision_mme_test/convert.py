"""Convert MME test Parquet shards to the canonical vision JSONL contract."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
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

CONVERSION_ID = "conversion/vision_mme_test"


def convert_mme(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    files = [Path(path).expanduser().resolve() for path in input_files]
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    grouped: dict[str, list[tuple[Path, int, dict[str, Any]]]] = defaultdict(list)
    for path, row_index, row in iter_parquet_rows(files):
        question_id = _required_string(row, "question_id", path, row_index)
        grouped[question_id].append((path, row_index, row))

    if not grouped:
        raise ConversionError("MME input contains no rows")
    samples: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for question_id, entries in grouped.items():
        if len(entries) != 2:
            raise ConversionError(f"MME question_id {question_id!r} has {len(entries)} rows; expected 2")
        category = _required_string(entries[0][2], "category", entries[0][0], entries[0][1])
        image_paths = []
        for path, row_index, row in entries:
            if _required_string(row, "category", path, row_index) != category:
                raise ConversionError(f"MME pair {question_id!r} crosses categories")
            image_paths.append(store.store(row.get("image"), label=f"{path}:{row_index}"))
        if image_paths[0] != image_paths[1]:
            raise ConversionError(f"MME pair {question_id!r} does not share one image")
        group_id = f"mme-test-{hashlib.sha256(question_id.encode('utf-8')).hexdigest()[:16]}"
        sample_ids = []
        for pair_position, (path, row_index, row) in enumerate(entries):
            answer = _required_string(row, "answer", path, row_index).strip().title()
            if answer not in {"Yes", "No"}:
                raise ConversionError(f"{path}:{row_index}: MME answer must be Yes or No")
            sample_id = f"{group_id}-q{pair_position}"
            sample_ids.append(sample_id)
            samples.append(
                {
                    "sample_id": sample_id,
                    "dataset": "MME",
                    "split": "test",
                    "question": _required_string(row, "question", path, row_index),
                    "images": [{"path": image_paths[0], "role": "image"}],
                    "choices": ["Yes", "No"],
                    "answer": answer,
                    "task_type": "yes_no",
                    "metadata": {
                        "category": category,
                        "pair_id": group_id,
                        "pair_position": pair_position,
                        "pair_size": 2,
                        "source_question_id": question_id,
                        "source_file": str(path),
                        "source_row_index": row_index,
                    },
                }
            )
        groups.append(
            {
                "group_id": group_id,
                "group_type": "mme_pair",
                "sample_ids": sample_ids,
                "category": category,
                "source_question_id": question_id,
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    write_jsonl(output / "groups.jsonl", groups)
    report = {
        "conversion_id": CONVERSION_ID,
        "version": "v1",
        "source_dataset": "lmms-lab-encoder/MME",
        "config": "default",
        "split": "test",
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
        "group_count": len(groups),
        "image_references": store.reference_count,
        "image_count": store.image_count,
        "deduplicated_images": store.reference_count - store.image_count,
        "output": {"samples": "samples.jsonl", "groups": "groups.jsonl"},
    }
    write_report(output / "conversion_report.json", report)
    return report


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
    convert_mme(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
