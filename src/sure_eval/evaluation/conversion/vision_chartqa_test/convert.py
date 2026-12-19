"""Convert ChartQA test Parquet to the canonical vision contract."""

from __future__ import annotations

import argparse
import re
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

CONVERSION_ID = "conversion/vision_chartqa_test"
_NUMBER_RE = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)$")


def convert_chartqa(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    files = [Path(path).expanduser().resolve() for path in input_files]
    if not files:
        raise ConversionError("ChartQA conversion requires at least one input file")
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    samples: list[dict[str, Any]] = []
    chart_type_counts: Counter[str] = Counter()
    answer_kind_counts: Counter[str] = Counter()
    task_type_counts: Counter[str] = Counter()

    for path, row_index, row in iter_parquet_rows(files):
        chart_type = _required_string(row, "type", path, row_index)
        question = _required_string(row, "question", path, row_index)
        answer = _required_string(row, "answer", path, row_index)
        answer_kind, numeric_value = _answer_kind(answer)
        task_type = {
            "numeric": "numeric",
            "yes_no": "yes_no",
            "text": "free_form",
        }[answer_kind]
        image_path = store.store(row.get("image"), label=f"{path}:{row_index}:image")
        sample_id = f"chartqa-test-{row_index:04d}"
        chart_type_counts[chart_type] += 1
        answer_kind_counts[answer_kind] += 1
        task_type_counts[task_type] += 1
        metadata: dict[str, Any] = {
            "benchmark_family": "OCR & Chart",
            "chartqa_type": chart_type,
            "answer_kind": answer_kind,
            "relaxed_accuracy": True,
            "source_file": str(path),
            "source_row_index": row_index,
        }
        if numeric_value is not None:
            metadata["numeric_value"] = numeric_value
        sample = {
                "sample_id": sample_id,
                "dataset": "ChartQA",
                "split": "test",
                "question": question,
                "images": [{"path": image_path, "role": "chart"}],
                "answer": answer,
                "task_type": task_type,
                "metadata": metadata,
            }
        samples.append(sample)

    if not samples:
        raise ConversionError("ChartQA input contains no rows")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    report = {
        "conversion_id": CONVERSION_ID,
        "version": "v2",
        "source_dataset": "lmms-lab/ChartQA",
        "config": "default",
        "split": "test",
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
        "chart_type_counts": dict(sorted(chart_type_counts.items())),
        "answer_kind_counts": dict(sorted(answer_kind_counts.items())),
        "task_type_counts": dict(sorted(task_type_counts.items())),
        "image_references": store.reference_count,
        "image_count": store.image_count,
        "deduplicated_images": store.reference_count - store.image_count,
        "output": {"samples": "samples.jsonl"},
    }
    write_report(output / "conversion_report.json", report)
    return report


def _answer_kind(answer: str) -> tuple[str, float | None]:
    stripped = answer.strip()
    if _NUMBER_RE.fullmatch(stripped):
        try:
            return "numeric", float(stripped)
        except ValueError:
            pass
    if stripped.casefold() in {"yes", "no"}:
        return "yes_no", None
    return "text", None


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
    convert_chartqa(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
