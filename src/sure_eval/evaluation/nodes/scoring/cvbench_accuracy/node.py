"""Score CV-Bench multiple-choice samples."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean
from typing import Any, Iterable

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.vision_answers import score_vision_response
from sure_eval.evaluation.vision_samples import (
    VisionPrediction,
    VisionSample,
    align_vision_predictions,
)

NODE_ID = "scoring/cvbench_accuracy"
NODE_VERSION = "v2"


def score_cvbench_samples(
    samples: Iterable[VisionSample],
    predictions: Iterable[VisionPrediction],
    *,
    dimension: str,
) -> PipelineNodeResult:
    """Compute CV-Bench overall, source, and task-level accuracy."""

    if dimension not in {"2D", "3D"}:
        raise ValueError(f"unsupported CV-Bench dimension: {dimension!r}")
    sample_rows = list(samples)
    if not sample_rows:
        raise ValueError("CV-Bench scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    per_sample: list[dict[str, Any]] = []
    sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sample, prediction in aligned:
        expected_dataset = f"CV-Bench-{dimension}"
        if sample.dataset != expected_dataset:
            raise ValueError(
                f"CV-Bench {dimension} scorer received dataset {sample.dataset!r}"
            )
        if sample.task_type != "multiple_choice":
            raise ValueError(
                f"CV-Bench sample {sample.sample_id} must be multiple_choice, "
                f"got {sample.task_type!r}"
            )
        sample_dimension = sample.metadata.get("dimension")
        if sample_dimension != dimension:
            raise ValueError(
                f"CV-Bench sample {sample.sample_id} has dimension {sample_dimension!r}, "
                f"expected {dimension!r}"
            )
        source = _required_metadata(sample, "source")
        task = _required_metadata(sample, "task")
        result = score_vision_response(
            sample,
            prediction.response,
            finish_reason=prediction.finish_reason,
        )
        row = {
            "sample_id": sample.sample_id,
            "source": source,
            "task": task,
            "reference_raw": sample.answer,
            "prediction_raw": prediction.response,
            "correct": result.correct,
            "reason": result.reason,
            "prediction": result.prediction.as_dict(),
            "reference": result.reference.as_dict(),
        }
        per_sample.append(row)
        sources[source].append(row)
        tasks[task].append(row)

    correct = sum(row["correct"] for row in per_sample)
    source_scores = _scores(sources)
    task_scores = _scores(tasks)
    source_accuracy = [value["accuracy"] for value in source_scores.values()]
    details = {
        "metric": "cvbench_accuracy",
        "dimension": dimension,
        "accuracy": correct / len(per_sample) if per_sample else 0.0,
        "source_macro_accuracy": fmean(source_accuracy) if source_accuracy else 0.0,
        "correct": correct,
        "total": len(per_sample),
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in per_sample),
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in per_sample),
        "source_scores": source_scores,
        "task_scores": task_scores,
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
            "source_aggregation",
            "task_aggregation",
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


def _required_metadata(sample: VisionSample, field: str) -> str:
    value = sample.metadata.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"CV-Bench sample {sample.sample_id} is missing metadata.{field}")
    return value
