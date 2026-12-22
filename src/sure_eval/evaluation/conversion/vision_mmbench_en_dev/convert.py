"""Convert MMBench English dev CircularEval rows."""

from __future__ import annotations

import argparse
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

CONVERSION_ID = "conversion/vision_mmbench_en_dev"
OPTION_FIELDS = ("A", "B", "C", "D")
_META_OPTION_MARKERS = (
    "both a",
    "all above",
    "none of these options",
    "all of these options",
    "none of the above",
    "all of the above",
)


def convert_mmbench(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    files = [Path(path).expanduser().resolve() for path in input_files]
    output = Path(output_dir).expanduser().resolve()
    store = ImageStore(output)
    grouped: dict[int, list[tuple[Path, int, dict[str, Any]]]] = defaultdict(list)
    for path, row_index, row in iter_parquet_rows(files):
        raw_index = row.get("index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise ConversionError(f"{path}:{row_index}: MMBench index must be an integer")
        grouped[raw_index % 1_000_000].append((path, row_index, row))

    samples: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for base_id, entries in sorted(grouped.items()):
        entries.sort(key=lambda item: int(item[2]["index"]) // 1_000_000)
        first = entries[0][2]
        canonical_choices = _choices(first, entries[0][0], entries[0][1])
        expected_rounds = set(range(len(entries)))
        actual_rounds = {int(row["index"]) // 1_000_000 for _, _, row in entries}
        if actual_rounds != expected_rounds:
            raise ConversionError(f"MMBench base_id {base_id} has non-contiguous rounds {actual_rounds}")
        round_rows: list[tuple[Path, int, dict[str, Any], list[str], str]] = []
        for path, row_index, row in entries:
            choices = _choices(row, path, row_index)
            answer = _answer(row, path, row_index)
            if sorted(choices) != sorted(canonical_choices):
                raise ConversionError(f"MMBench base_id {base_id} has inconsistent choice values")
            if answer not in "ABCD"[: len(choices)]:
                raise ConversionError(f"{path}:{row_index}: invalid MMBench answer {answer!r}")
            round_rows.append((path, row_index, row, choices, answer))

        layout = _infer_circular_layout(
            [item[3] for item in round_rows], canonical_choices, base_id=base_id
        )
        group_id = f"mmbench-en-dev-{base_id}"
        sample_ids: list[str] = []
        correct_texts: set[str] = set()
        image_paths: set[str] = set()
        for path, row_index, row, choices, answer in round_rows:
            round_id = int(row["index"]) // 1_000_000
            correct_texts.add(choices[ord(answer) - ord("A")])
            image_paths.add(store.store(row.get("image"), label=f"{path}:{row_index}"))
            sample_id = f"{group_id}-r{round_id}"
            sample_ids.append(sample_id)
            samples.append(
                {
                    "sample_id": sample_id,
                    "dataset": "MMBench",
                    "split": "en/dev",
                    "question": _required_string(row, "question", path, row_index),
                    "images": [{"path": next(iter(image_paths)), "role": "image"}],
                    "choices": choices,
                    "answer": answer,
                    "task_type": "multiple_choice",
                    "metadata": {
                        "base_id": base_id,
                        "round_id": round_id,
                        "round_count": len(entries),
                        "category": row.get("category", ""),
                        "l2_category": row.get("L2-category", ""),
                        "hint": row.get("hint", ""),
                        "source_index": int(row["index"]),
                        "source_file": str(path),
                        "source_row_index": row_index,
                    },
                }
            )
        if len(image_paths) != 1:
            raise ConversionError(f"MMBench base_id {base_id} does not share one image")
        if len(correct_texts) != 1:
            raise ConversionError(f"MMBench base_id {base_id} has inconsistent correct option text")
        groups.append(
            {
                "group_id": group_id,
                "group_type": "mmbench_circular",
                "sample_ids": sample_ids,
                "round_count": len(entries),
                "expected_round_count": layout["expected_round_count"],
                "complete": layout["complete"],
                "source_rounds_preserved": True,
                "base_id": base_id,
            }
        )
        if layout["repair"] is not None:
            if layout["repair"]["type"] == "source_three_round_meta_option":
                groups[-1]["repair"] = layout["repair"]
            else:
                groups[-1]["source_anomaly"] = layout["repair"]

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "samples.jsonl", samples)
    write_jsonl(output / "groups.jsonl", groups)
    report = {
        "conversion_id": CONVERSION_ID,
        "version": "v2",
        "source_dataset": "lmms-lab-encoder/MMBench",
        "config": "en",
        "split": "dev",
        "source_files": source_report(files),
        "input_rows": len(samples),
        "output_rows": len(samples),
        "group_count": len(groups),
        "incomplete_group_count": sum(not group["complete"] for group in groups),
        "repaired_group_count": sum("repair" in group for group in groups),
        "repair_summary": {
            "source_three_round_meta_option_groups": sum(
                group.get("repair", {}).get("type") == "source_three_round_meta_option"
                for group in groups
            ),
            "unresolved_incomplete_group_ids": [
                group["group_id"] for group in groups if not group["complete"]
            ],
        },
        "image_references": store.reference_count,
        "image_count": store.image_count,
        "deduplicated_images": store.reference_count - store.image_count,
        "output": {"samples": "samples.jsonl", "groups": "groups.jsonl"},
    }
    write_report(output / "conversion_report.json", report)
    return report


def _infer_circular_layout(
    round_choices: list[list[str]], canonical_choices: list[str], *, base_id: int
) -> dict[str, Any]:
    """Infer the source's effective CircularEval layout without synthesizing rows.

    MMBench contains a source-side exception where four option columns are
    exported with only three CircularEval rows: the first three options rotate
    and a meta option in column D remains fixed.  That pattern is validated
    explicitly.  Other mismatches remain incomplete so the converter cannot
    silently invent a missing round.
    """

    option_count = len(canonical_choices)
    round_count = len(round_choices)
    if round_count == option_count:
        return {
            "expected_round_count": option_count,
            "complete": True,
            "repair": None,
        }

    if (
        option_count == 4
        and round_count == 3
        and _is_meta_option(canonical_choices[3])
        and _matches_three_round_prefix_cycle(round_choices, canonical_choices[:3])
    ):
        return {
            "expected_round_count": 3,
            "complete": True,
            "repair": {
                "type": "source_three_round_meta_option",
                "fixed_option": "D",
                "reason": (
                    "source provides three circular rounds for A-C while the "
                    "meta option in D remains fixed"
                ),
            },
        }

    # Keep the source rows intact and expose the unresolved anomaly to the
    # scorer/report rather than synthesizing a fourth prompt.
    return {
        "expected_round_count": option_count,
        "complete": False,
        "repair": {
            "type": "unresolved_incomplete_source_group",
            "reason": (
                f"source has {round_count} rounds for {option_count} options; "
                f"base_id={base_id} does not match the supported three-round "
                "meta-option pattern"
            ),
        },
    }


def _is_meta_option(value: str) -> bool:
    normalized = " ".join(value.strip().lower().split())
    return any(marker in normalized for marker in _META_OPTION_MARKERS)


def _matches_three_round_prefix_cycle(
    round_choices: list[list[str]], canonical_prefix: list[str]
) -> bool:
    if len(round_choices) != 3 or len(canonical_prefix) != 3:
        return False
    fixed_suffix = round_choices[0][3:]
    for round_id, choices in enumerate(round_choices):
        shift = round_id % len(canonical_prefix)
        expected_prefix = (
            canonical_prefix[-shift:] + canonical_prefix[:-shift]
            if shift
            else canonical_prefix
        )
        if choices[:3] != expected_prefix or choices[3:] != fixed_suffix:
            return False
    return True


def _choices(row: dict[str, Any], path: Path, row_index: int) -> list[str]:
    values = []
    for field in OPTION_FIELDS:
        value = row.get(field)
        if value is None or str(value).strip().lower() == "nan":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ConversionError(f"{path}:{row_index}: invalid MMBench option {field}")
        values.append(value)
    if len(values) < 2:
        raise ConversionError(f"{path}:{row_index}: MMBench needs at least two options")
    return values


def _answer(row: dict[str, Any], path: Path, row_index: int) -> str:
    value = row.get("answer")
    if not isinstance(value, str) or value not in "ABCD":
        raise ConversionError(f"{path}:{row_index}: answer must be A, B, C, or D")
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
    convert_mmbench(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
