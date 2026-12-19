"""Score OCRBench v1 multi-reference answers."""

from __future__ import annotations

import re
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

NODE_ID = "scoring/ocrbench_score"
NODE_VERSION = "v2"
_THOUSANDS_SEPARATOR_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_MARKDOWN_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+(?!\d)")
_MARKDOWN_EMPHASIS_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|`([^`]+)`")
_NON_DIGIT_PERIOD_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")
_NON_DIGIT_COMMA_RE = re.compile(r"(?<!\d),|,(?!\d)")
_NON_DIGIT_COLON_RE = re.compile(r"(?<!\d):|:(?!\d)")
_PRESERVED_OPERATOR_RE = re.compile(r"\s*([\[\]{}()<>+\-*/=^_%&|~#@$\\])\s*")
_TRANSLATION = str.maketrans(
    {
        "®": " ",
        "™": " ",
        "©": " ",
        '"': " ",
        "“": " ",
        "”": " ",
        ";": " ",
        "!": " ",
        "?": " ",
    }
)
_MATH_MARKER_RE = re.compile(r"[\\^_{}=]|\$")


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
        truncated = is_truncated_finish_reason(prediction.finish_reason)
        correct = False if truncated else _matches_reference(prediction.response, references)
        reason = (
            "truncated_response"
            if truncated
            else ("reference_substring_match" if correct else "reference_substring_no_match")
        )
        row = {
            "sample_id": sample.sample_id,
            "source_dataset": sample.metadata.get("source_dataset", ""),
            "question_type": sample.metadata.get("question_type", ""),
            "reference_answers": references,
            "prediction_raw": prediction.response,
            "correct": correct,
            "reason": reason,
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
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in per_sample),
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in per_sample),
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


def _punctuation_normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = _MARKDOWN_EMPHASIS_RE.sub(
        lambda match: next(group for group in match.groups() if group is not None),
        normalized,
    )
    normalized = _MARKDOWN_BULLET_RE.sub(" ", normalized)
    normalized = _THOUSANDS_SEPARATOR_RE.sub("", normalized)
    normalized = normalized.translate(_TRANSLATION)
    normalized = _NON_DIGIT_PERIOD_RE.sub(" ", normalized)
    normalized = _NON_DIGIT_COMMA_RE.sub(" ", normalized)
    normalized = _NON_DIGIT_COLON_RE.sub(" ", normalized)
    normalized = _PRESERVED_OPERATOR_RE.sub(r"\1", normalized)
    return " ".join(normalized.split()).strip()


def _math_normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().replace("$", "")
    return "".join(normalized.split())


def _is_math_text(value: str) -> bool:
    return bool(_MATH_MARKER_RE.search(value))


def _alnum_length(value: str) -> int:
    return sum(character.isalnum() for character in value)


def _matches_reference(prediction: str, references: Iterable[Any]) -> bool:
    normalized_prediction = _normalize(prediction)
    reference_texts = [str(reference) for reference in references]
    if any(
        reference and reference in normalized_prediction
        for reference in (_normalize(text) for text in reference_texts)
    ):
        return True
    punctuation_prediction = _punctuation_normalize(prediction)
    math_prediction = _math_normalize(prediction) if _is_math_text(prediction) else None
    for reference in reference_texts:
        if _alnum_length(reference) < 3:
            continue
        normalized_reference = _punctuation_normalize(reference)
        if normalized_reference and normalized_reference in punctuation_prediction:
            return True
        if math_prediction is not None and _is_math_text(reference):
            math_reference = _math_normalize(reference)
            if math_reference and math_reference in math_prediction:
                return True
    return False


def _scores(groups: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, rows in sorted(groups.items()):
        correct = sum(row["correct"] for row in rows)
        result[name] = {"accuracy": correct / len(rows) if rows else 0.0, "correct": correct, "total": len(rows)}
    return result
