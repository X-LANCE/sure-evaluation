"""Shared answer extraction and comparison for visual benchmark samples.

This module deliberately stays independent of dataset metrics. It turns raw
model text into a typed answer and provides the common comparison operation;
dataset scorers can then add ANLS, OCRBench, CircularEval, or relaxed numeric
aggregation without reimplementing answer extraction.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from string import punctuation
from sure_eval.evaluation.vision_samples import VisionSample

_OPTION_MARKER_RE = re.compile(
    r"\b(?:answer|option|choice|letter)\s*(?:is|:|=)?\s*\(?([A-Z])\)?\b",
    re.IGNORECASE,
)
_LEADING_OPTION_RE = re.compile(r"^\s*\(?([A-Z])\)?(?:[.):]|$)", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+)|(?:\d+(?:\.\d*)?|\.\d+))"
    r"(?:[eE][-+]?\d+)?%?(?![\w.])"
)
_YES_NO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


@dataclass(frozen=True)
class VisionAnswer:
    """One extracted or reference answer with its normalized representation."""

    raw: str
    task_type: str
    normalized: str | None = None
    option_indices: tuple[int, ...] = ()
    numeric_value: Decimal | None = None
    numeric_percent: bool = False
    valid: bool = False
    ambiguous: bool = False
    extraction_method: str = ""

    @property
    def option_letters(self) -> tuple[str, ...]:
        return tuple(chr(ord("A") + index) for index in self.option_indices)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation for pipeline reports."""

        return {
            "raw": self.raw,
            "task_type": self.task_type,
            "normalized": self.normalized,
            "option_indices": list(self.option_indices),
            "option_letters": list(self.option_letters),
            "numeric_value": (
                format(self.numeric_value, "f") if self.numeric_value is not None else None
            ),
            "numeric_percent": self.numeric_percent,
            "valid": self.valid,
            "ambiguous": self.ambiguous,
            "extraction_method": self.extraction_method,
        }


@dataclass(frozen=True)
class VisionAnswerScore:
    """Comparison of one raw response against one canonical sample."""

    correct: bool
    prediction: VisionAnswer
    reference: VisionAnswer
    reason: str

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation for pipeline reports."""

        return {
            "correct": self.correct,
            "prediction": self.prediction.as_dict(),
            "reference": self.reference.as_dict(),
            "reason": self.reason,
        }


def normalize_vision_text(
    value: str, *, case_sensitive: bool = False, strip_punctuation: bool = True
) -> str:
    """Normalize whitespace and Unicode for exact visual-answer matching."""

    normalized = unicodedata.normalize("NFKC", value).strip()
    normalized = " ".join(normalized.split())
    if strip_punctuation:
        normalized = normalized.strip(punctuation + "。！？；：，、")
    return normalized if case_sensitive else normalized.casefold()


def extract_vision_answer(sample: VisionSample, response: str) -> VisionAnswer:
    """Extract a typed answer from raw model output for one sample."""

    if not isinstance(response, str):
        raise TypeError("vision model response must be a string")
    if sample.task_type == "multiple_choice":
        return _extract_multiple_choice(response, sample.choices)
    if sample.task_type == "yes_no":
        return _extract_yes_no(response)
    if sample.task_type == "numeric":
        return _extract_numeric(response)
    if sample.task_type == "free_form":
        normalized = normalize_vision_text(response)
        return VisionAnswer(
            raw=response,
            task_type="free_form",
            normalized=normalized or None,
            valid=bool(normalized),
            extraction_method="free_form_text",
        )
    raise ValueError(f"unsupported vision task_type: {sample.task_type!r}")


def extract_reference_answer(sample: VisionSample) -> VisionAnswer:
    """Convert a canonical sample answer into the same typed representation."""

    if sample.answer is None:
        raise ValueError(f"sample {sample.sample_id} has no reference answer")
    if sample.task_type == "free_form":
        normalized = normalize_vision_text(sample.answer)
        return VisionAnswer(
            raw=sample.answer,
            task_type="free_form",
            normalized=normalized or None,
            valid=bool(normalized),
            extraction_method="reference_text",
        )
    if sample.task_type == "multiple_choice":
        parsed = _extract_multiple_choice(sample.answer, sample.choices)
        metadata_indices = sample.metadata.get("answer_choice_indices")
        if isinstance(metadata_indices, list) and all(
            isinstance(index, int) and not isinstance(index, bool) for index in metadata_indices
        ):
            indices = tuple(index for index in metadata_indices if 0 <= index < len(sample.choices))
            if indices:
                return VisionAnswer(
                    raw=sample.answer,
                    task_type="multiple_choice",
                    normalized=normalize_vision_text(sample.answer),
                    option_indices=indices,
                    valid=True,
                    ambiguous=len({normalize_vision_text(sample.choices[i]) for i in indices}) > 1,
                    extraction_method="reference_choice_metadata",
                )
        return parsed
    if sample.task_type == "yes_no":
        return _extract_yes_no(sample.answer)
    if sample.task_type == "numeric":
        return _extract_numeric(sample.answer)
    raise ValueError(f"unsupported vision task_type: {sample.task_type!r}")


def score_vision_response(
    sample: VisionSample,
    response: str,
    *,
    absolute_tolerance: Decimal | float | str = Decimal("0"),
    relative_tolerance: Decimal | float | str = Decimal("0"),
) -> VisionAnswerScore:
    """Extract and compare one response using generic task semantics."""

    prediction = extract_vision_answer(sample, response)
    reference = extract_reference_answer(sample)
    if not prediction.valid or not reference.valid:
        return VisionAnswerScore(False, prediction, reference, "invalid_answer")
    if sample.task_type == "multiple_choice":
        if prediction.ambiguous:
            return VisionAnswerScore(False, prediction, reference, "ambiguous_choice")
        overlap = set(prediction.option_indices) & set(reference.option_indices)
        return VisionAnswerScore(bool(overlap), prediction, reference, "choice_match")
    if sample.task_type == "yes_no":
        correct = prediction.normalized == reference.normalized
        return VisionAnswerScore(correct, prediction, reference, "yes_no_match")
    if sample.task_type == "numeric":
        correct = numeric_equal(
            prediction.numeric_value,
            reference.numeric_value,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            prediction_percent=prediction.numeric_percent,
            reference_percent=reference.numeric_percent,
        )
        return VisionAnswerScore(correct, prediction, reference, "numeric_match")

    references = _reference_texts(sample)
    normalized_prediction = prediction.normalized
    correct = normalized_prediction is not None and any(
        normalized_prediction == normalize_vision_text(reference_text)
        for reference_text in references
    )
    return VisionAnswerScore(correct, prediction, reference, "reference_text_match")


def numeric_equal(
    prediction: Decimal | None,
    reference: Decimal | None,
    *,
    absolute_tolerance: Decimal | float | str = Decimal("0"),
    relative_tolerance: Decimal | float | str = Decimal("0"),
    prediction_percent: bool = False,
    reference_percent: bool = False,
) -> bool:
    """Compare numeric answers with optional absolute and relative tolerance."""

    if prediction is None or reference is None or prediction_percent != reference_percent:
        return False
    absolute = _decimal(absolute_tolerance)
    relative = _decimal(relative_tolerance)
    if absolute < 0 or relative < 0:
        raise ValueError("numeric tolerances must be non-negative")
    difference = abs(prediction - reference)
    allowed = max(absolute, abs(reference) * relative)
    return difference <= allowed


def _extract_multiple_choice(response: str, choices: tuple[str, ...]) -> VisionAnswer:
    valid_letters = {chr(ord("A") + index): index for index in range(len(choices))}
    explicit = [match.group(1).upper() for match in _OPTION_MARKER_RE.finditer(response)]
    if not explicit and response.strip().upper() in valid_letters:
        explicit = [response.strip().upper()]
    if explicit:
        explicit_indices = tuple(
            dict.fromkeys(valid_letters[letter] for letter in explicit if letter in valid_letters)
        )
        if explicit_indices:
            return VisionAnswer(
                raw=response,
                task_type="multiple_choice",
                normalized=response.strip().casefold(),
                option_indices=explicit_indices,
                valid=True,
                ambiguous=len(explicit_indices) > 1,
                extraction_method="option_letter",
            )

    exact = _exact_choice_matches(response, choices)
    if exact:
        distinct_texts = {normalize_vision_text(choices[index]) for index in exact}
        return VisionAnswer(
            raw=response,
            task_type="multiple_choice",
            normalized=normalize_vision_text(response),
            option_indices=exact,
            valid=True,
            ambiguous=len(distinct_texts) > 1,
            extraction_method="choice_text_exact",
        )

    leading = _LEADING_OPTION_RE.match(response)
    if leading:
        leading_letter = leading.group(1).upper()
        if leading_letter in valid_letters:
            return VisionAnswer(
                raw=response,
                task_type="multiple_choice",
                normalized=response.strip().casefold(),
                option_indices=(valid_letters[leading_letter],),
                valid=True,
                extraction_method="option_letter",
            )

    normalized_response = normalize_vision_text(response)

    matches = tuple(
        index
        for index, choice in sorted(
            enumerate(choices), key=lambda item: len(normalize_vision_text(item[1])), reverse=True
        )
        if normalize_vision_text(choice) and normalize_vision_text(choice) in normalized_response
    )
    if matches:
        distinct_texts = {normalize_vision_text(choices[index]) for index in matches}
        return VisionAnswer(
            raw=response,
            task_type="multiple_choice",
            normalized=normalized_response or None,
            option_indices=matches,
            valid=True,
            ambiguous=len(distinct_texts) > 1,
            extraction_method="choice_text_substring",
        )
    return VisionAnswer(
        raw=response,
        task_type="multiple_choice",
        normalized=normalized_response or None,
        valid=False,
        extraction_method="unresolved",
    )


def _exact_choice_matches(response: str, choices: tuple[str, ...]) -> tuple[int, ...]:
    normalized_response = normalize_vision_text(response)
    if not normalized_response:
        return ()
    return tuple(
        index
        for index, choice in enumerate(choices)
        if normalized_response == normalize_vision_text(choice)
    )


def _extract_yes_no(response: str) -> VisionAnswer:
    matches = [match.group(1).casefold() for match in _YES_NO_RE.finditer(response)]
    unique = tuple(dict.fromkeys(matches))
    if len(unique) == 1:
        return VisionAnswer(
            raw=response,
            task_type="yes_no",
            normalized=unique[0],
            valid=True,
            extraction_method="yes_no_token",
        )
    return VisionAnswer(
        raw=response,
        task_type="yes_no",
        normalized=unique[0] if len(unique) == 1 else None,
        valid=False,
        ambiguous=len(unique) > 1,
        extraction_method="unresolved",
    )


def _extract_numeric(response: str) -> VisionAnswer:
    matches = list(_NUMBER_RE.finditer(response))
    if not matches:
        return VisionAnswer(
            raw=response, task_type="numeric", valid=False, extraction_method="unresolved"
        )
    match = matches[-1]
    raw_number = match.group(0)
    percent = raw_number.endswith("%")
    number_text = raw_number[:-1] if percent else raw_number
    number_text = number_text.replace(",", "")
    try:
        value = Decimal(number_text)
    except InvalidOperation:
        return VisionAnswer(
            raw=response, task_type="numeric", valid=False, extraction_method="unresolved"
        )
    return VisionAnswer(
        raw=response,
        task_type="numeric",
        normalized=format(value, "f"),
        numeric_value=value,
        numeric_percent=percent,
        valid=True,
        extraction_method="last_numeric_token",
    )


def _reference_texts(sample: VisionSample) -> list[str]:
    value = sample.metadata.get("reference_answers")
    if isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value):
        return value
    if sample.answer is None:
        return []
    return [sample.answer]


def _decimal(value: Decimal | float | str) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))
