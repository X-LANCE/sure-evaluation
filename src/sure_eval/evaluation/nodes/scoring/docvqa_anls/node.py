"""Score DocVQA validation answers with multi-reference ANLS."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from typing import Any, Iterable

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.vision_samples import (
    VisionPrediction,
    VisionSample,
    align_vision_predictions,
    is_truncated_finish_reason,
)

NODE_ID = "scoring/docvqa_anls"
NODE_VERSION = "v2"
ANLS_THRESHOLD = 0.5


def score_docvqa_samples(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> PipelineNodeResult:
    sample_rows = list(samples)
    if not sample_rows:
        raise ValueError("DocVQA scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    per_sample: list[dict[str, Any]] = []
    question_types: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample, prediction in aligned:
        if sample.dataset != "DocVQA":
            raise ValueError(f"DocVQA scorer received dataset {sample.dataset!r}")
        references = sample.metadata.get("reference_answers")
        if not isinstance(references, list) or not references:
            references = [sample.answer or ""]
        truncated = is_truncated_finish_reason(prediction.finish_reason)
        pred = _normalize(prediction.response)
        similarities = [_anls(pred, _normalize(str(reference))) for reference in references]
        score = 0.0 if truncated else (max(similarities) if similarities else 0.0)
        if truncated:
            reason = "truncated_response"
        elif score == 1.0:
            reason = "anls_exact_match"
        elif score > 0.0:
            reason = "anls_partial_match"
        else:
            reason = "anls_no_match"
        row = {
            "sample_id": sample.sample_id,
            "question_types": sample.metadata.get("question_types", []),
            "reference_answers": references,
            "prediction_raw": prediction.response,
            "anls": score,
            "exact": score == 1.0,
            "reason": reason,
        }
        per_sample.append(row)
        for question_type in sample.metadata.get("question_types", []):
            question_types[str(question_type)].append(row)
    details = {
        "metric": "anls",
        "anls": sum(row["anls"] for row in per_sample) / len(per_sample),
        "exact_accuracy": sum(row["exact"] for row in per_sample) / len(per_sample),
        "total": len(per_sample),
        "threshold": ANLS_THRESHOLD,
        "invalid_predictions": 0,
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in per_sample),
        "question_type_scores": _scores(question_types),
        "per_sample": per_sample,
    }
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details=details,
        internal_stages=("prediction_alignment", "multi_reference_normalization", "normalized_levenshtein", "thresholding", "question_type_aggregation"),
    )


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()).strip()


def _anls(prediction: str, reference: str) -> float:
    if not prediction or not reference:
        return 0.0
    distance = _levenshtein(prediction, reference)
    score = 1.0 - distance / max(len(prediction), len(reference))
    return score if score >= ANLS_THRESHOLD else 0.0


def _levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[right_index] + 1, previous[right_index - 1] + (left_char != right_char)))
        previous = current
    return previous[-1]


def _scores(groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {
        name: {"anls": sum(row["anls"] for row in rows) / len(rows), "total": len(rows)}
        for name, rows in sorted(groups.items())
    }
