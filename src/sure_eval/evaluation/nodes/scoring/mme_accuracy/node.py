"""Score MME yes/no answers and its paired ACC+ protocol."""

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

NODE_ID = "scoring/mme_accuracy"
NODE_VERSION = "v2"


def score_mme_samples(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> PipelineNodeResult:
    """Compute MME single-question ACC and paired-question ACC+."""

    sample_rows = list(samples)
    prediction_rows = list(predictions)
    if not sample_rows:
        raise ValueError("MME scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, prediction_rows)
    per_sample: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sample, prediction in aligned:
        if sample.dataset != "MME":
            raise ValueError(f"MME scorer received dataset {sample.dataset!r}")
        if sample.task_type != "yes_no":
            raise ValueError(
                f"MME sample {sample.sample_id} must have task_type='yes_no', "
                f"got {sample.task_type!r}"
            )
        pair_id = sample.metadata.get("pair_id")
        category = sample.metadata.get("category")
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError(f"MME sample {sample.sample_id} is missing metadata.pair_id")
        if not isinstance(category, str) or not category:
            raise ValueError(f"MME sample {sample.sample_id} is missing metadata.category")
        result = score_vision_response(
            sample,
            prediction.response,
            finish_reason=prediction.finish_reason,
        )
        row = {
            "sample_id": sample.sample_id,
            "pair_id": pair_id,
            "pair_position": sample.metadata.get("pair_position"),
            "category": category,
            "reference_raw": sample.answer,
            "prediction_raw": prediction.response,
            "correct": result.correct,
            "reason": result.reason,
            "prediction": result.prediction.as_dict(),
            "reference": result.reference.as_dict(),
        }
        per_sample.append(row)
        groups[pair_id].append(row)
        categories[category].append(row)

    per_group: list[dict[str, Any]] = []
    for pair_id, rows in sorted(groups.items()):
        positions = [row["pair_position"] for row in rows]
        if len(rows) != 2 or sorted(positions) != [0, 1]:
            raise ValueError(
                f"MME pair {pair_id!r} must contain positions 0 and 1 exactly; "
                f"got {positions!r}"
            )
        per_group.append(
            {
                "pair_id": pair_id,
                "category": rows[0]["category"],
                "sample_ids": [row["sample_id"] for row in rows],
                "correct": all(row["correct"] for row in rows),
                "sample_correct": [row["correct"] for row in rows],
            }
        )

    category_scores = _category_scores(categories, groups)
    correct = sum(row["correct"] for row in per_sample)
    pair_correct = sum(row["correct"] for row in per_group)
    total = len(per_sample)
    pair_total = len(per_group)
    details = {
        "metric": "mme_accuracy",
        "acc": correct / total if total else 0.0,
        "acc_plus": pair_correct / pair_total if pair_total else 0.0,
        "correct": correct,
        "total": total,
        "pair_correct": pair_correct,
        "pair_total": pair_total,
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in per_sample),
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in per_sample),
        "category_scores": category_scores,
        "per_sample": per_sample,
        "per_group": per_group,
    }
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details=details,
        internal_stages=(
            "prediction_alignment",
            "vision_answer_extraction",
            "single_question_accuracy",
            "paired_question_accuracy",
            "category_aggregation",
        ),
    )


def _category_scores(
    categories: dict[str, list[dict[str, Any]]],
    groups: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for category, rows in sorted(categories.items()):
        category_pair_rows = [
            group_rows
            for group_rows in groups.values()
            if group_rows[0]["category"] == category
        ]
        correct = sum(row["correct"] for row in rows)
        pair_correct = sum(all(row["correct"] for row in pair) for pair in category_pair_rows)
        result[category] = {
            "acc": correct / len(rows) if rows else 0.0,
            "acc_plus": pair_correct / len(category_pair_rows) if category_pair_rows else 0.0,
            "correct": correct,
            "total": len(rows),
            "pair_correct": pair_correct,
            "pair_total": len(category_pair_rows),
        }
    return result
