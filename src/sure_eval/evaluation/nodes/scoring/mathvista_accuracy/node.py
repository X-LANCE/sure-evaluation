"""Score MathVista answers by question and answer type."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any, Iterable

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.vision_answers import (
    VisionAnswerScore,
    extract_vision_answer,
    extract_reference_answer,
    numeric_equal,
    score_vision_response,
)
from sure_eval.evaluation.vision_samples import (
    VisionPrediction,
    VisionSample,
    align_vision_predictions,
    is_truncated_finish_reason,
)

NODE_ID = "scoring/mathvista_accuracy"
NODE_VERSION = "v2"


def score_mathvista_samples(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> PipelineNodeResult:
    sample_rows = list(samples)
    if not sample_rows:
        raise ValueError("MathVista scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    per_sample: list[dict[str, Any]] = []
    dimensions: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for sample, prediction in aligned:
        if sample.dataset != "MathVista":
            raise ValueError(f"MathVista scorer received dataset {sample.dataset!r}")
        answer_type = str(sample.metadata.get("answer_type") or _answer_type_from_task(sample))
        result = _score_one(
            sample,
            prediction.response,
            answer_type,
            finish_reason=prediction.finish_reason,
        )
        row = {
            "sample_id": sample.sample_id,
            "question_type": sample.metadata.get("question_type", sample.task_type),
            "answer_type": answer_type,
            "source": sample.metadata.get("source", ""),
            "category": sample.metadata.get("category", ""),
            "task": sample.metadata.get("task", ""),
            "context": sample.metadata.get("context", ""),
            "grade": sample.metadata.get("grade", ""),
            "language": sample.metadata.get("language", ""),
            "skills": sample.metadata.get("skills", []),
            "reference_raw": sample.answer,
            "prediction_raw": prediction.response,
            "correct": result.correct,
            "reason": result.reason,
            "prediction": result.prediction.as_dict(),
            "reference": result.reference.as_dict(),
        }
        per_sample.append(row)
        for dimension in ("question_type", "answer_type", "source", "category", "task", "context", "grade", "language"):
            value = row[dimension]
            if value:
                dimensions[dimension][str(value)].append(row)
        for skill in row["skills"] if isinstance(row["skills"], list) else []:
            dimensions["skills"][str(skill)].append(row)

    correct = sum(row["correct"] for row in per_sample)
    details = {
        "metric": "mathvista_accuracy",
        "accuracy": correct / len(per_sample) if per_sample else 0.0,
        "correct": correct,
        "total": len(per_sample),
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in per_sample),
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in per_sample),
        "breakdowns": {name: _scores(groups) for name, groups in sorted(dimensions.items())},
        "per_sample": per_sample,
    }
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details=details,
        internal_stages=(
            "prediction_alignment",
            "answer_type_normalization",
            "vision_answer_extraction",
            "accuracy",
            "metadata_breakdowns",
        ),
    )


def _score_one(
    sample: VisionSample, response: str, answer_type: str, *, finish_reason: str = ""
):
    if answer_type == "integer":
        prediction = extract_vision_answer(sample, response)
        reference = extract_reference_answer(sample)
        if is_truncated_finish_reason(finish_reason):
            return VisionAnswerScore(False, prediction, reference, "truncated_response")
        if not prediction.valid or not reference.valid:
            return VisionAnswerScore(False, prediction, reference, "invalid_answer")
        correct = numeric_equal(
            prediction.numeric_value,
            reference.numeric_value,
            prediction_percent=prediction.numeric_percent,
            reference_percent=reference.numeric_percent,
            percent_mode=_percent_mode(sample),
        )
        return VisionAnswerScore(
            correct, prediction, reference, "integer_match" if correct else "integer_mismatch"
        )
    if answer_type == "float":
        percent_mode = _percent_mode(sample)
        precision = sample.metadata.get("precision")
        if isinstance(precision, (int, float)) and not isinstance(precision, bool):
            tolerance = Decimal("0.5") * (Decimal(10) ** (-int(precision)))
            return score_vision_response(
                sample,
                response,
                absolute_tolerance=tolerance,
                percent_mode=percent_mode,
                finish_reason=finish_reason,
            )
        return score_vision_response(
            sample, response, percent_mode=percent_mode, finish_reason=finish_reason
        )
    return score_vision_response(sample, response, finish_reason=finish_reason)


def _percent_mode(sample: VisionSample) -> str:
    unit = sample.metadata.get("unit")
    if isinstance(unit, str) and ("%" in unit or "percent" in unit.casefold()):
        return "percentage_points"
    question_text = f"{sample.question}\n{sample.prompt}"
    if "%" in question_text or "percent" in question_text.casefold():
        return "percentage_points"
    return "semantic"


def _answer_type_from_task(sample: VisionSample) -> str:
    if sample.task_type == "multiple_choice":
        return "text"
    if sample.task_type == "numeric":
        return "float"
    return "list"


def _scores(groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, rows in sorted(groups.items()):
        correct = sum(row["correct"] for row in rows)
        result[name] = {"accuracy": correct / len(rows) if rows else 0.0, "correct": correct, "total": len(rows)}
    return result
