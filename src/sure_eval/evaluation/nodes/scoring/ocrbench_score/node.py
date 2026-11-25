"""Score OCRBench v1 multi-reference answers."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from typing import Any, Iterable

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.vision_samples import VisionPrediction, VisionSample, align_vision_predictions

NODE_ID = "scoring/ocrbench_score"
NODE_VERSION = "v1"


def score_ocrbench_samples(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> PipelineNodeResult:
    sample_rows = list(samples)
    if not sample_rows:
        raise ValueError("OCRBench scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    per_sample: list[dict[str, Any]] = []
    datasets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    question_types: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample, prediction in aligned:
        if sample.dataset != "OCRBench":
            raise ValueError(f"OCRBench scorer received dataset {sample.dataset!r}")
        references = sample.metadata.get("reference_answers")
        if not isinstance(references, list) or not references:
            references = [sample.answer or ""]
        normalized_prediction = _normalize(prediction.response)
        normalized_references = [_normalize(str(reference)) for reference in references]
        correct = any(reference and reference in normalized_prediction for reference in normalized_references)
        row = {
            "sample_id": sample.sample_id,
            "source_dataset": sample.metadata.get("source_dataset", ""),
            "question_type": sample.metadata.get("question_type", ""),
            "reference_answers": references,
            "prediction_raw": prediction.response,
            "correct": correct,
        }
        per_sample.append(row)
        datasets[str(row["source_dataset"])].append(row)
        question_types[str(row["question_type"])].append(row)
    correct = sum(row["correct"] for row in per_sample)
    details = {
        "metric": "ocrbench_score",
        "score": correct / len(per_sample) if per_sample else 0.0,
        "score_100": 100.0 * correct / len(per_sample) if per_sample else 0.0,
        "correct": correct,
        "total": len(per_sample),
        "dataset_scores": _scores(datasets),
        "question_type_scores": _scores(question_types),
        "per_sample": per_sample,
    }
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details=details,
        internal_stages=("prediction_alignment", "multi_reference_normalization", "substring_match", "dataset_aggregation"),
    )


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()).strip()


def _scores(groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, rows in sorted(groups.items()):
        correct = sum(row["correct"] for row in rows)
        result[name] = {"accuracy": correct / len(rows) if rows else 0.0, "correct": correct, "total": len(rows)}
    return result
