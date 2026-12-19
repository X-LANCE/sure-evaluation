"""Score ChartQA with the official relaxed numeric accuracy rule."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from typing import Any, Iterable

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.vision_answers import score_vision_response
from sure_eval.evaluation.vision_samples import (
    VisionPrediction,
    VisionSample,
    align_vision_predictions,
)

NODE_ID = "scoring/chartqa_relaxed"
NODE_VERSION = "v2"
RELATIVE_TOLERANCE = Decimal("0.05")


def score_chartqa_samples(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> PipelineNodeResult:
    sample_rows = list(samples)
    if not sample_rows:
        raise ValueError("ChartQA scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    per_sample: list[dict[str, Any]] = []
    dimensions: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for sample, prediction in aligned:
        if sample.dataset != "ChartQA":
            raise ValueError(f"ChartQA scorer received dataset {sample.dataset!r}")
        answer_kind = str(sample.metadata.get("answer_kind") or _answer_kind(sample))
        scoring_sample = (
            replace(sample, task_type="yes_no")
            if answer_kind == "yes_no" and sample.task_type != "yes_no"
            else sample
        )
        tolerance = RELATIVE_TOLERANCE if answer_kind == "numeric" else Decimal("0")
        result = score_vision_response(
            scoring_sample,
            prediction.response,
            relative_tolerance=tolerance,
            percent_mode="percentage_points",
            finish_reason=prediction.finish_reason,
        )
        row = {
            "sample_id": sample.sample_id,
            "source_type": sample.metadata.get("chartqa_type", ""),
            "answer_kind": answer_kind,
            "reference_raw": sample.answer,
            "prediction_raw": prediction.response,
            "correct": result.correct,
            "reason": result.reason,
            "prediction": result.prediction.as_dict(),
            "reference": result.reference.as_dict(),
        }
        per_sample.append(row)
        for dimension in ("source_type", "answer_kind"):
            value = row[dimension]
            if value:
                dimensions[dimension][str(value)].append(row)

    correct = sum(row["correct"] for row in per_sample)
    details = {
        "metric": "relaxed_accuracy",
        "accuracy": correct / len(per_sample) if per_sample else 0.0,
        "accuracy_100": 100.0 * correct / len(per_sample) if per_sample else 0.0,
        "correct": correct,
        "total": len(per_sample),
        "numeric_tolerance": str(RELATIVE_TOLERANCE),
        "numeric_accuracy": _dimension_accuracy(per_sample, "numeric"),
        "text_accuracy": _dimension_accuracy(per_sample, "text"),
        "yes_no_accuracy": _dimension_accuracy(per_sample, "yes_no"),
        "source_type_scores": _scores(dimensions["source_type"]),
        "answer_kind_scores": _scores(dimensions["answer_kind"]),
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in per_sample),
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in per_sample),
        "per_sample": per_sample,
    }
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details=details,
        internal_stages=(
            "prediction_alignment",
            "answer_kind_normalization",
            "vision_answer_extraction",
            "relaxed_numeric_accuracy",
            "text_exact_accuracy",
            "metadata_aggregation",
        ),
    )


def _answer_kind(sample: VisionSample) -> str:
    if sample.task_type == "numeric":
        return "numeric"
    return "text"


def _dimension_accuracy(rows: list[dict[str, Any]], answer_kind: str) -> float:
    selected = [row for row in rows if row["answer_kind"] == answer_kind]
    return sum(row["correct"] for row in selected) / len(selected) if selected else 0.0


def _scores(groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "accuracy": sum(row["correct"] for row in rows) / len(rows) if rows else 0.0,
            "correct": sum(row["correct"] for row in rows),
            "total": len(rows),
        }
        for name, rows in sorted(groups.items())
    }
