"""Score MMBench CircularEval groups."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.vision_answers import score_vision_response
from sure_eval.evaluation.vision_samples import (
    VisionPrediction,
    VisionSample,
    align_vision_predictions,
)

NODE_ID = "scoring/mmbench_circular"
NODE_VERSION = "v2"


def score_mmbench_samples(
    samples: Iterable[VisionSample],
    predictions: Iterable[VisionPrediction],
    groups: Iterable[dict[str, Any]],
) -> PipelineNodeResult:
    """Compute round accuracy and all-round CircularEval accuracy."""

    sample_rows = list(samples)
    group_rows = list(groups)
    if not sample_rows:
        raise ValueError("MMBench scoring requires at least one sample")
    if not group_rows:
        raise ValueError("MMBench scoring requires a nonempty group manifest")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    by_sample: dict[str, dict[str, Any]] = {}
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sample, prediction in aligned:
        if sample.dataset != "MMBench":
            raise ValueError(f"MMBench scorer received dataset {sample.dataset!r}")
        if sample.task_type != "multiple_choice":
            raise ValueError(
                f"MMBench sample {sample.sample_id} must be multiple_choice, "
                f"got {sample.task_type!r}"
            )
        result = score_vision_response(
            sample,
            prediction.response,
            finish_reason=prediction.finish_reason,
        )
        row = {
            "sample_id": sample.sample_id,
            "base_id": sample.metadata.get("base_id"),
            "round_id": sample.metadata.get("round_id"),
            "category": sample.metadata.get("category", ""),
            "reference_raw": sample.answer,
            "prediction_raw": prediction.response,
            "correct": result.correct,
            "reason": result.reason,
            "prediction": result.prediction.as_dict(),
            "reference": result.reference.as_dict(),
        }
        by_sample[sample.sample_id] = row
        categories[str(row["category"] or "unknown")].append(row)

    per_group: list[dict[str, Any]] = []
    incomplete_group_ids: list[str] = []
    for group in group_rows:
        group_id = _required_group_string(group, "group_id")
        sample_ids = group.get("sample_ids")
        if not isinstance(sample_ids, list) or not sample_ids:
            raise ValueError(f"MMBench group {group_id!r} has no sample_ids")
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError(f"MMBench group {group_id!r} has duplicate sample_ids")
        missing = [sample_id for sample_id in sample_ids if sample_id not in by_sample]
        if missing:
            raise ValueError(f"MMBench group {group_id!r} references missing samples: {missing}")
        complete = bool(group.get("complete"))
        rows = [by_sample[sample_id] for sample_id in sample_ids]
        group_result = {
            "group_id": group_id,
            "base_id": group.get("base_id"),
            "round_count": group.get("round_count", len(rows)),
            "expected_round_count": group.get("expected_round_count", len(rows)),
            "complete": complete,
            "correct": all(row["correct"] for row in rows),
            "sample_ids": sample_ids,
            "sample_correct": [row["correct"] for row in rows],
        }
        per_group.append(group_result)
        if not complete:
            incomplete_group_ids.append(group_id)

    covered_sample_ids = {
        sample_id for group in group_rows for sample_id in group.get("sample_ids", [])
    }
    extra_samples = sorted(set(by_sample) - covered_sample_ids)
    if extra_samples:
        raise ValueError(f"MMBench samples are absent from group manifest: {extra_samples[:10]}")

    complete_groups = [group for group in per_group if group["complete"]]
    correct_rounds = sum(row["correct"] for row in by_sample.values())
    correct_groups = sum(group["correct"] for group in complete_groups)
    category_scores = _category_scores(categories, per_group)
    details = {
        "metric": "mmbench_circular_accuracy",
        "round_accuracy": correct_rounds / len(by_sample) if by_sample else 0.0,
        "circular_accuracy": correct_groups / len(complete_groups) if complete_groups else 0.0,
        "round_correct": correct_rounds,
        "round_total": len(by_sample),
        "group_correct": correct_groups,
        "group_total": len(complete_groups),
        "manifest_group_total": len(per_group),
        "incomplete_group_count": len(incomplete_group_ids),
        "incomplete_group_ids": incomplete_group_ids,
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in by_sample.values()),
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in by_sample.values()),
        "category_scores": category_scores,
        "per_group": per_group,
        "per_sample": list(by_sample.values()),
    }
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details=details,
        internal_stages=(
            "prediction_alignment",
            "vision_answer_extraction",
            "round_accuracy",
            "complete_group_filtering",
            "circular_group_accuracy",
            "category_aggregation",
        ),
    )


def _category_scores(
    categories: dict[str, list[dict[str, Any]]], groups: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for category, rows in sorted(categories.items()):
        sample_ids = {row["sample_id"] for row in rows}
        category_groups = [
            group
            for group in groups
            if set(group["sample_ids"]).intersection(sample_ids)
        ]
        complete_groups = [group for group in category_groups if group["complete"]]
        correct_groups = sum(group["correct"] for group in complete_groups)
        correct_rounds = sum(row["correct"] for row in rows)
        result[category] = {
            "round_accuracy": correct_rounds / len(rows) if rows else 0.0,
            "circular_accuracy": (
                correct_groups / len(complete_groups) if complete_groups else 0.0
            ),
            "round_correct": correct_rounds,
            "round_total": len(rows),
            "group_correct": correct_groups,
            "group_total": len(complete_groups),
        }
    return result


def _required_group_string(group: dict[str, Any], field: str) -> str:
    value = group.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"MMBench group field {field!r} must be a nonempty string")
    return value
