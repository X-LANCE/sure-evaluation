"""Score MMMU validation samples."""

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

NODE_ID = "scoring/mmmu_accuracy"
NODE_VERSION = "v1"


def score_mmmu_samples(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> PipelineNodeResult:
    """Compute MMMU overall, subject, and question-type accuracy."""

    sample_rows = list(samples)
    if not sample_rows:
        raise ValueError("MMMU scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    per_sample: list[dict[str, Any]] = []
    subjects: dict[str, list[dict[str, Any]]] = defaultdict(list)
    question_types: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample, prediction in aligned:
        if sample.dataset != "MMMU":
            raise ValueError(f"MMMU scorer received dataset {sample.dataset!r}")
        subject = sample.metadata.get("subject")
        if not isinstance(subject, str) or not subject:
            raise ValueError(f"MMMU sample {sample.sample_id} is missing metadata.subject")
        question_type = str(sample.metadata.get("question_type") or sample.task_type)
        result = score_vision_response(sample, prediction.response)
        row = {
            "sample_id": sample.sample_id,
            "subject": subject,
            "question_type": question_type,
            "reference_raw": sample.answer,
            "prediction_raw": prediction.response,
            "correct": result.correct,
            "reason": result.reason,
            "prediction": result.prediction.as_dict(),
            "reference": result.reference.as_dict(),
        }
        per_sample.append(row)
        subjects[subject].append(row)
        question_types[question_type].append(row)

    correct = sum(row["correct"] for row in per_sample)
    details = {
        "metric": "mmmu_accuracy",
        "accuracy": correct / len(per_sample) if per_sample else 0.0,
        "correct": correct,
        "total": len(per_sample),
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in per_sample),
        "subject_scores": _scores(subjects),
        "question_type_scores": _scores(question_types),
        "per_sample": per_sample,
    }
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details=details,
        internal_stages=(
            "prediction_alignment",
            "vision_answer_extraction",
            "overall_accuracy",
            "subject_aggregation",
            "question_type_aggregation",
        ),
    )


def _scores(groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, rows in sorted(groups.items()):
        correct = sum(row["correct"] for row in rows)
        result[name] = {
            "accuracy": correct / len(rows) if rows else 0.0,
            "correct": correct,
            "total": len(rows),
        }
    return result
