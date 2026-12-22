"""Score MMMU validation samples."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from typing import Any, Iterable

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.vision_answers import (
    VisionAnswer,
    VisionAnswerScore,
    normalize_vision_text,
    score_vision_response,
)
from sure_eval.evaluation.vision_samples import (
    VisionPrediction,
    VisionSample,
    align_vision_predictions,
    is_truncated_finish_reason,
)

NODE_ID = "scoring/mmmu_accuracy"
NODE_VERSION = "v2"

# DOMAIN_CAT2SUB_CAT in MMMU-Benchmark/MMMU, mmmu/utils/data_utils.py.
DOMAIN_SUBJECTS = {
    "Art and Design": ("Art", "Art_Theory", "Design", "Music"),
    "Business": ("Accounting", "Economics", "Finance", "Manage", "Marketing"),
    "Science": ("Biology", "Chemistry", "Geography", "Math", "Physics"),
    "Health and Medicine": (
        "Basic_Medical_Science", "Clinical_Medicine", "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy", "Public_Health",
    ),
    "Humanities and Social Science": ("History", "Literature", "Sociology", "Psychology"),
    "Tech and Engineering": (
        "Agriculture", "Architecture_and_Engineering", "Computer_Science", "Electronics",
        "Energy_and_Power", "Materials", "Mechanical_Engineering",
    ),
}
SUBJECT_DOMAIN = {subject: domain for domain, members in DOMAIN_SUBJECTS.items() for subject in members}


def score_mmmu_samples(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> PipelineNodeResult:
    """Compute MMMU overall, domain, subject, and question-type accuracy."""

    sample_rows = list(samples)
    if not sample_rows:
        raise ValueError("MMMU scoring requires at least one sample")
    aligned = align_vision_predictions(sample_rows, list(predictions))
    per_sample: list[dict[str, Any]] = []
    subjects: dict[str, list[dict[str, Any]]] = defaultdict(list)
    domains: dict[str, list[dict[str, Any]]] = defaultdict(list)
    question_types: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample, prediction in aligned:
        if sample.dataset != "MMMU":
            raise ValueError(f"MMMU scorer received dataset {sample.dataset!r}")
        subject = sample.metadata.get("subject")
        if not isinstance(subject, str) or not subject:
            raise ValueError(f"MMMU sample {sample.sample_id} is missing metadata.subject")
        question_type = str(sample.metadata.get("question_type") or sample.task_type)
        domain = SUBJECT_DOMAIN.get(subject, "unclassified")
        result = (
            _score_mmmu_open(sample, prediction.response, prediction.finish_reason)
            if sample.task_type == "free_form"
            else score_vision_response(
                sample, prediction.response, finish_reason=prediction.finish_reason
            )
        )
        row = {
            "sample_id": sample.sample_id,
            "subject": subject,
            "domain": domain,
            "question_type": question_type,
            "reference_raw": sample.answer,
            "prediction_raw": prediction.response,
            "correct": result.correct,
            "reason": result.reason,
            "prediction": result.prediction.as_dict(),
            "reference": result.reference.as_dict(),
        }
        if sample.task_type == "free_form":
            row["parsed_prediction"] = _mmmu_open_candidates(prediction.response)
            row["parsed_references"] = [
                value
                for answer in _mmmu_reference_answers(sample)
                for value in _mmmu_normalize_open(answer)
            ]
        per_sample.append(row)
        subjects[subject].append(row)
        domains[domain].append(row)
        question_types[question_type].append(row)

    correct = sum(row["correct"] for row in per_sample)
    details = {
        "metric": "mmmu_accuracy",
        "accuracy": correct / len(per_sample) if per_sample else 0.0,
        "correct": correct,
        "total": len(per_sample),
        "invalid_predictions": sum(row["reason"] == "invalid_answer" for row in per_sample),
        "truncated_predictions": sum(row["reason"] == "truncated_response" for row in per_sample),
        "open_answer_policy": {
            "upstream": "https://github.com/MMMU-Benchmark/MMMU",
            "revision": "aa9b70da92c2825b3d544d1a11b36856bd92f6c3",
            "source_path": "mmmu/utils/eval_utils.py",
            "functions": ["parse_open_response", "eval_open"],
        },
        "subject_scores": _scores(subjects),
        "domain_scores": _scores(domains),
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
            "domain_aggregation",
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


def _mmmu_reference_answers(sample: VisionSample) -> list[str]:
    references = sample.metadata.get("reference_answers")
    if isinstance(references, list) and all(isinstance(item, str) and item.strip() for item in references):
        return references
    if not isinstance(sample.answer, str) or not sample.answer.strip():
        return []
    try:
        parsed = ast.literal_eval(sample.answer)
    except (SyntaxError, ValueError):
        parsed = None
    if isinstance(parsed, list) and all(isinstance(item, str) and item.strip() for item in parsed):
        return parsed
    return [sample.answer]


def _mmmu_normalize_open(value: str) -> list[str | float]:
    """Match upstream normalize_str, including its single-character boundary rule."""
    stripped = value.strip()
    try:
        numeric = float(stripped.replace(",", ""))
    except ValueError:
        lowered = stripped.lower()
        return [" " + lowered, lowered + " "] if len(lowered) == 1 else [lowered]
    return [round(numeric, 2)]


def _mmmu_open_candidates(response: str) -> list[str | float]:
    """Port upstream parse_open_response without broadening its candidate selection.

    Preserve the upstream lowercase-before-split order and use '=' only for the
    final subresponse. All number patterns and two-decimal rounding are upstream
    behavior, including their edge cases.
    """
    text = response.strip().strip(".").lower()
    segments = re.split(r"\.\s(?=[A-Z])|\n", text)
    indicators = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
    key_responses: list[str] = []
    for index, segment in enumerate(segments):
        if index == len(segments) - 1:
            indicators.append("=")
        shortest: str | None = None
        for indicator in indicators:
            if indicator in segment:
                tail = segment.split(indicator)[-1].strip()
                if not shortest or len(tail) < len(shortest):
                    shortest = tail
        if shortest and shortest.strip() not in {":", ",", ".", "!", "?", ";", "'"}:
            key_responses.append(shortest)
    if not key_responses:
        key_responses = [text]
    candidates = key_responses.copy()
    patterns = (
        r"-?\b\d{1,3}(?:,\d{3})+\b",
        r"-?\d+(?:\.\d+)?[eE][+-]?\d+",
        r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])",
    )
    for key_response in key_responses:
        for pattern in patterns:
            candidates.extend(re.findall(pattern, key_response))
    normalized: list[str | float] = []
    for candidate in candidates:
        for value in _mmmu_normalize_open(candidate):
            if value not in normalized:
                normalized.append(value)
    return normalized


def _score_mmmu_open(
    sample: VisionSample, response: str, finish_reason: str = ""
) -> VisionAnswerScore:
    references = _mmmu_reference_answers(sample)
    normalized_references = [
        value for reference in references for value in _mmmu_normalize_open(reference)
    ]
    candidates = _mmmu_open_candidates(response)
    correct = False
    for candidate in candidates:
        for reference in normalized_references:
            if isinstance(reference, float):
                if isinstance(candidate, float) and candidate == reference:
                    correct = True
            elif isinstance(candidate, str) and reference in candidate:
                correct = True
            if correct:
                break
        if correct:
            break
    prediction = VisionAnswer(
        raw=response,
        task_type="free_form",
        normalized=normalize_vision_text(response) or None,
        valid=bool(response.strip()),
        extraction_method="mmmu_official_open_parser",
    )
    reference = VisionAnswer(
        raw=sample.answer or "",
        task_type="free_form",
        normalized=normalize_vision_text(sample.answer or "") or None,
        valid=bool(references),
        extraction_method="mmmu_official_open_reference",
    )
    if is_truncated_finish_reason(finish_reason):
        return VisionAnswerScore(False, prediction, reference, "truncated_response")
    if not prediction.valid or not reference.valid:
        return VisionAnswerScore(False, prediction, reference, "invalid_answer")
    return VisionAnswerScore(
        correct=correct,
        prediction=prediction,
        reference=reference,
        reason="mmmu_open_match" if correct else "mmmu_open_no_match",
    )
