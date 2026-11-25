"""Convert MathVista testmini Parquet to the canonical vision contract."""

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

CONVERSION_ID = "conversion/vision_mathvista_testmini"


def convert_mathvista(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    files = [Path(path).expanduser().resolve() for path in input_files]
    if not files:
        raise ConversionError("MathVista conversion requires at least one input file")
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    samples: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    question_type_counts: Counter[str] = Counter()
    answer_type_counts: Counter[str] = Counter()
    task_type_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    ambiguous_choice_ids: list[str] = []

    for path, row_index, row in iter_parquet_rows(files):
        pid = _required_string(row, "pid", path, row_index)
        if pid in seen_pids:
            raise ConversionError(f"duplicate MathVista pid: {pid}")
        seen_pids.add(pid)
        question_type = _required_string(row, "question_type", path, row_index)
        answer_type = _required_string(row, "answer_type", path, row_index)
        if question_type not in {"multi_choice", "free_form"}:
            raise ConversionError(
                f"{path}:{row_index}: unsupported MathVista question_type {question_type!r}"
            )
        if answer_type not in {"text", "integer", "float", "list"}:
            raise ConversionError(
                f"{path}:{row_index}: unsupported MathVista answer_type {answer_type!r}"
            )

        choices = _choices(row.get("choices"), question_type, path, row_index)
        answer = _required_string(row, "answer", path, row_index)
        matching_indices = _matching_choice_indices(answer, choices)
        if question_type == "multi_choice" and not matching_indices:
            raise ConversionError(
                f"{path}:{row_index}: MathVista answer does not match any choice: {answer!r}"
            )
        task_type = _task_type(question_type, answer_type, path, row_index)
        source = _metadata_string(row.get("metadata"), "source", path, row_index)
        image = row.get("decoded_image")
        image_path = store.store(image, label=f"{path}:{row_index}:decoded_image")
        sample_id = f"mathvista-testmini-{pid}"
        question_type_counts[question_type] += 1
        answer_type_counts[answer_type] += 1
        task_type_counts[task_type] += 1
        source_counts[source] += 1
        if len(matching_indices) > 1:
            ambiguous_choice_ids.append(sample_id)

        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            raise ConversionError(f"{path}:{row_index}: metadata must be an object")
        sample_metadata = {
            "benchmark_family": "Knowledge",
            "pid": pid,
            "question_type": question_type,
            "answer_type": answer_type,
            "answer_value": answer,
            "answer_choice_indices": matching_indices,
            "answer_choice_letters": [
                chr(ord("A") + index) for index in matching_indices
            ],
            "answer_choice_ambiguous": len(matching_indices) > 1,
            "unit": row.get("unit"),
            "precision": row.get("precision"),
            "source_image": _optional_string(row.get("image")),
            "source_file": str(path),
            "source_row_index": row_index,
        }
        sample_metadata.update(metadata)
        sample = {
                "sample_id": sample_id,
                "dataset": "MathVista",
                "split": "testmini",
                "question": _required_string(row, "question", path, row_index),
                "images": [{"path": image_path, "role": "image"}],
                "answer": answer,
                "task_type": task_type,
                "prompt": _required_string(row, "query", path, row_index),
                "metadata": sample_metadata,
            }
        if choices:
            sample["choices"] = choices
        samples.append(sample)

    if len(samples) != 1000:
        raise ConversionError(f"MathVista testmini expected 1000 rows, got {len(samples)}")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    report = {
        "conversion_id": CONVERSION_ID,
        "version": "v1",
        "source_dataset": "AI4Math/MathVista",
        "config": "default",
        "split": "testmini",
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
        "question_type_counts": dict(sorted(question_type_counts.items())),
        "answer_type_counts": dict(sorted(answer_type_counts.items())),
        "task_type_counts": dict(sorted(task_type_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "ambiguous_choice_count": len(ambiguous_choice_ids),
        "ambiguous_choice_sample_ids": ambiguous_choice_ids,
        "image_references": store.reference_count,
        "image_count": store.image_count,
        "deduplicated_images": store.reference_count - store.image_count,
        "output": {"samples": "samples.jsonl"},
    }
    write_report(output / "conversion_report.json", report)
    return report


def _choices(
    value: Any, question_type: str, path: Path, row_index: int
) -> list[str]:
    if question_type == "free_form":
        if value not in (None, []):
            raise ConversionError(f"{path}:{row_index}: free-form MathVista row has choices")
        return []
    if not isinstance(value, list) or len(value) < 2:
        raise ConversionError(f"{path}:{row_index}: MathVista choices need at least two items")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConversionError(f"{path}:{row_index}: MathVista choices must be nonempty strings")
    return value


def _matching_choice_indices(answer: str, choices: list[str]) -> list[int]:
    exact = [index for index, choice in enumerate(choices) if choice == answer]
    if exact:
        return exact
    folded_answer = answer.strip().casefold()
    return [
        index for index, choice in enumerate(choices) if choice.strip().casefold() == folded_answer
    ]


def _task_type(
    question_type: str, answer_type: str, path: Path, row_index: int
) -> str:
    if question_type == "multi_choice":
        if answer_type != "text":
            raise ConversionError(
                f"{path}:{row_index}: MathVista multi_choice answer_type must be text"
            )
        return "multiple_choice"
    if answer_type in {"integer", "float"}:
        return "numeric"
    if answer_type == "list":
        return "free_form"
    raise ConversionError(f"{path}:{row_index}: unsupported free-form answer_type {answer_type!r}")


def _metadata_string(value: Any, field: str, path: Path, row_index: int) -> str:
    if not isinstance(value, dict):
        raise ConversionError(f"{path}:{row_index}: metadata must be an object")
    result = value.get(field)
    if not isinstance(result, str) or not result.strip():
        raise ConversionError(f"{path}:{row_index}: metadata.{field} must be nonempty")
    return result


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
    convert_mathvista(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
