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
from sure_eval.evaluation.vision_samples import VisionSample, is_truncated_finish_reason

_OPTION_MARKER_RE = re.compile(
    r"\b(?:answer|option|choice|letter)\b\s*(?:is|:|=)?\s*\(?([A-Z])\)?\b",
    re.IGNORECASE,
)
_LEADING_OPTION_RE = re.compile(r"^\s*\(?([A-Z])\)?(?:[.):]|$)", re.IGNORECASE)
_LEADING_NUMBER_OPTION_RE = re.compile(r"^\s*\(?(\d{1,2})\)?(?:[.):](?!\d)|$)")
_NUMERIC_SEPARATORS = ", \u00a0\u202f\u2009\u2007"
_NUMERIC_SEPARATOR_CLASS = "[" + _NUMERIC_SEPARATORS + "]"
_SIMPLE_NUMBER = (
    r"[-+−－]?(?:(?:\d{1,3}(?:" + _NUMERIC_SEPARATOR_CLASS + r"\d{3})+(?:\.\d+)?)|"
    r"(?:\d+\.\d+)|(?:\.\d+)|(?:\d+))"
)
_NUMBER_SUFFIX = (
    r"(?:[eE][-+−－]?\d+"
    r"|\^\s*\{?\s*[-+−－]?\d+\s*\}?"
    r"|\s*(?:\\times|×)\s*10\s*\^\s*\{?\s*[-+−－]?\d+\s*\}?)?"
)
_LATEX_FRACTION = (
    r"\\frac\s*\{\s*" + _SIMPLE_NUMBER + r"\s*\}\s*\{\s*" + _SIMPLE_NUMBER + r"\s*\}"
)
_NUMBER_TOKEN = (
    r"(?<![\w.,])(?:" + _LATEX_FRACTION + r"|" + _SIMPLE_NUMBER + _NUMBER_SUFFIX + r")%?(?!\w)"
)
_NUMBER_RE = re.compile(_NUMBER_TOKEN)
_FRACTION_PARSE_RE = re.compile(
    r"\\frac\s*\{\s*(?P<numerator>" + _SIMPLE_NUMBER + r")\s*\}\s*"
    r"\{\s*(?P<denominator>" + _SIMPLE_NUMBER + r")\s*\}"
)
_LATEX_POWER_PARSE_RE = re.compile(
    r"^\s*(?P<base>" + _SIMPLE_NUMBER + r")\s*\^\s*\{?\s*(?P<exponent>[-+−－]?\d+)\s*\}?\s*$"
)
_LATEX_TIMES_TEN_PARSE_RE = re.compile(
    r"^\s*(?P<mantissa>" + _SIMPLE_NUMBER + r")\s*(?:\\times|×)\s*10\s*"
    r"\^\s*\{?\s*(?P<exponent>[-+−－]?\d+)\s*\}?\s*$"
)
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_TEXT_ANSWER_MARKER_RE = re.compile(
    r"(?i)\b(?:final\s+answer|answer|option|choice)\b\s*(?:is|was|:|=)\s*"
)
_FREE_FORM_ANSWER_MARKER_RE = re.compile(
    r"(?i)\b(?:final\s+answer|answer|答案)\b\s*(?:is|was|:|=)\s*"
)
_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\ufe63": "-",
        "\uff0d": "-",
    }
)
_PROMPT_HINT_LINE_RE = re.compile(
    r"(?i)\b(?:hint|e\.g\.|for example|example values?)\b"
)
_BOLD_SPAN_RE = re.compile(r"\*\*(.+?)\*\*")
_ANSWER_MARKER_RE = re.compile(
    r"(?i)(?:final\s+answer|final\s+result|final\s+value|答案|^\s*\**\s*answer\b|(?<=\*)\s*answer\b)"
    r"(?=[ \t\r]*(?:\*\*|__)?[ \t\r]*(?:is|was|are|were\b|[:：=]|$))",
    re.MULTILINE,
)
_COPULA_NUMBER_RE = re.compile(
    r"(?i)(?:is|was|are|were|equals?|=)\s*"
    r"(?:just\s+above\s+|just\s+below\s+|approximately\s+|about\s+|around\s+|over\s+|under\s+|~\s*)?"
    r"\**\s*[$€£¥]?\s*(" + _NUMBER_TOKEN + r")"
)
_STRONG_ANSWER_KEYWORD_RE = re.compile(
    r"(?i)\b(?:answer|value|percentage|percent|result|average|sum|total|ratio|difference|"
    r"product|peak|peaks?|peaked|reaches?|reached|rate|highest|lowest|maximum|minimum|"
    r"estimate|number|therefore|thus|hence)\b"
)
_ANSWER_CONTEXT_BEFORE_RE = re.compile(
    r"(?i)(?:is|was|are|were|equals?|=|:|reaches?|reached|peaks?|peaked|had|has|have|got|"
    r"by|at|in|into|over|under|as|of|received|receives|representing|represents|"
    r"approximately|about|around|~)\s*"
    r"(?:just\s+above\s+|just\s+below\s+|approximately\s+|about\s+|around\s+|over\s+|under\s+)?"
    r"\**\s*[$€£¥]?\s*$"
)
_YEAR_CONTEXT_RE = re.compile(r"(?i)\bin\s+(?:the\s+)?(?:year\s+)?\**\s*$")
_YES_NO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_YES_NO_LABEL_PREFIX = (
    r"(?:\([A-Za-z0-9]{1,2}\)[.):]?|[A-Za-z0-9]{1,2}[.):])?\s*"
    r"(?:\*\*|__)?\s*"
)
_YES_NO_EXPLICIT_RE = re.compile(
    r"(?i)(?:final\s+answer|final\s+result|answer|答案)\s*(?:is|was|:|=)?\s*"
    r"(?:\*\*|__)?\s*(yes|no)\b(?!\s*(?:and|or)\b)"
)
_LEADING_YES_NO_RE = re.compile(
    r"^\s*(?:\*\*|__)?\s*" + _YES_NO_LABEL_PREFIX + r"(yes|no)\b(?!\s*(?:and|or)\b)",
    re.IGNORECASE,
)
_STANDALONE_YES_NO_RE = re.compile(
    r"^\s*(?:\*\*|__)?\s*" + _YES_NO_LABEL_PREFIX + r"(yes|no)\b[.!]?\s*(?:\*\*|__)?\s*$",
    re.IGNORECASE,
)
_FINAL_YES_NO_STATEMENT_RE = re.compile(
    r"(?i)(?:therefore|thus|hence|so|conclusion)\b[^.\n]{0,60}?"
    r"\b(yes|no)\b(?!\s*(?:and|or)\b)"
)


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


_FREE_FORM_EDGE_PUNCTUATION = frozenset(",;:?\"'`*。；：？，、！")


def _matched_outer_pair(text: str, opener: str, closer: str) -> bool:
    if len(text) < 2 or text[0] != opener or text[-1] != closer:
        return False
    depth = 0
    for index, character in enumerate(text):
        if character == opener:
            depth += 1
        elif character == closer:
            depth -= 1
        if depth == 0 and index != len(text) - 1:
            return False
    return depth == 0


def _strip_free_form_edges(value: str) -> str:
    text = value
    while text:
        changed = False
        if text[0] in _FREE_FORM_EDGE_PUNCTUATION:
            text = text[1:]
            changed = True
        elif text[0] == "!":
            text = text[1:]
            changed = True
        elif text[0] == "." and not (len(text) > 1 and text[1].isdigit()):
            text = text[1:]
            changed = True
        elif text[0] == "[" and _matched_outer_pair(text, "[", "]"):
            text = text[1:-1]
            changed = True
        if changed:
            continue
        if text and text[-1] in _FREE_FORM_EDGE_PUNCTUATION:
            text = text[:-1]
            changed = True
        elif text.endswith("!"):
            factorial_run = len(text) - len(text.rstrip("!"))
            previous = text[:-factorial_run]
            if not (previous and (previous[-1].isdigit() or previous[-1] in ")]}")):
                text = previous
                changed = True
        elif text.endswith("."):
            text = text[:-1]
            changed = True
        elif text.endswith("]") and _matched_outer_pair(text, "[", "]"):
            text = text[1:-1]
            changed = True
        if not changed:
            break
    return text


def normalize_vision_text(
    value: str, *, case_sensitive: bool = False, strip_punctuation: bool = True
) -> str:
    """Normalize free-form answer text while preserving mathematical semantics."""

    normalized = unicodedata.normalize("NFKC", value.translate(_DASH_TRANSLATION)).strip()
    normalized = " ".join(normalized.split())
    if strip_punctuation:
        normalized = _strip_free_form_edges(normalized)
    return normalized if case_sensitive else normalized.casefold()


def normalize_choice_text(value: str, *, case_sensitive: bool = False) -> str:
    """Normalize multiple-choice option text without stripping semantic punctuation."""

    normalized = unicodedata.normalize("NFKC", value.translate(_DASH_TRANSLATION)).strip()
    normalized = " ".join(normalized.split())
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
        return _extract_free_form(response)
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
                    normalized=normalize_choice_text(sample.answer),
                    option_indices=indices,
                    valid=True,
                    ambiguous=len({normalize_choice_text(sample.choices[i]) for i in indices}) > 1,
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
    percent_mode: str = "semantic",
    finish_reason: str = "",
) -> VisionAnswerScore:
    """Extract and compare one response using generic task semantics."""

    prediction = extract_vision_answer(sample, response)
    reference = extract_reference_answer(sample)
    if is_truncated_finish_reason(finish_reason):
        return VisionAnswerScore(False, prediction, reference, "truncated_response")
    if not prediction.valid or not reference.valid:
        return VisionAnswerScore(False, prediction, reference, "invalid_answer")
    if sample.task_type == "multiple_choice":
        if prediction.ambiguous:
            return VisionAnswerScore(False, prediction, reference, "ambiguous_choice")
        overlap = set(prediction.option_indices) & set(reference.option_indices)
        correct = bool(overlap)
        return VisionAnswerScore(
            correct, prediction, reference, "choice_match" if correct else "choice_mismatch"
        )
    if sample.task_type == "yes_no":
        correct = prediction.normalized == reference.normalized
        return VisionAnswerScore(
            correct, prediction, reference, "yes_no_match" if correct else "yes_no_mismatch"
        )
    if sample.task_type == "numeric":
        correct = numeric_equal(
            prediction.numeric_value,
            reference.numeric_value,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            prediction_percent=prediction.numeric_percent,
            reference_percent=reference.numeric_percent,
            percent_mode=percent_mode,
        )
        return VisionAnswerScore(
            correct, prediction, reference, "numeric_match" if correct else "numeric_mismatch"
        )

    references = _reference_texts(sample)
    normalized_prediction = prediction.normalized
    correct = normalized_prediction is not None and any(
        normalized_prediction == normalize_vision_text(reference_text)
        for reference_text in references
    )
    return VisionAnswerScore(
        correct,
        prediction,
        reference,
        "reference_text_match" if correct else "reference_text_mismatch",
    )


def numeric_equal(
    prediction: Decimal | None,
    reference: Decimal | None,
    *,
    absolute_tolerance: Decimal | float | str = Decimal("0"),
    relative_tolerance: Decimal | float | str = Decimal("0"),
    prediction_percent: bool = False,
    reference_percent: bool = False,
    percent_mode: str = "semantic",
) -> bool:
    """Compare numeric answers with optional tolerances and percent semantics.

    ``semantic`` treats a percent marker as a scale factor (``50%`` equals
    ``0.5`` and ``0.5%`` does not equal ``0.5``). ``percentage_points`` treats
    the marker as a unit annotation and compares displayed values (``62%``
    equals reference ``62``), matching ChartQA's percentage-point convention.
    """

    if prediction is None or reference is None:
        return False
    if percent_mode not in {"semantic", "percentage_points"}:
        raise ValueError(f"unsupported percent_mode: {percent_mode!r}")
    if percent_mode == "semantic":
        if prediction_percent:
            prediction = prediction / Decimal("100")
        if reference_percent:
            reference = reference / Decimal("100")
    absolute = _decimal(absolute_tolerance)
    relative = _decimal(relative_tolerance)
    if absolute < 0 or relative < 0:
        raise ValueError("numeric tolerances must be non-negative")
    difference = abs(prediction - reference)
    allowed = max(absolute, abs(reference) * relative)
    return difference <= allowed


def _extract_multiple_choice(response: str, choices: tuple[str, ...]) -> VisionAnswer:
    valid_letters = {chr(ord("A") + index): index for index in range(len(choices))}
    explicit = [
        match.group(1).upper()
        for match in _OPTION_MARKER_RE.finditer(response)
        if not _is_article_letter_match(response, match)
    ]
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
        distinct_texts = {normalize_choice_text(choices[index]) for index in exact}
        return VisionAnswer(
            raw=response,
            task_type="multiple_choice",
            normalized=normalize_choice_text(response),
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

    leading_number = _LEADING_NUMBER_OPTION_RE.match(response)
    if leading_number:
        option_number = int(leading_number.group(1))
        if 1 <= option_number <= len(choices):
            index = option_number - 1
            choice_text = normalize_choice_text(choices[index])
            indices = tuple(
                duplicate_index
                for duplicate_index, choice in enumerate(choices)
                if choice_text and normalize_choice_text(choice) == choice_text
            ) or (index,)
            return VisionAnswer(
                raw=response,
                task_type="multiple_choice",
                normalized=response.strip().casefold(),
                option_indices=indices,
                valid=True,
                extraction_method="option_number",
            )

    marked_indices = _marked_text_choice_matches(response, choices)
    if marked_indices:
        return VisionAnswer(
            raw=response,
            task_type="multiple_choice",
            normalized=normalize_choice_text(response) or None,
            option_indices=marked_indices,
            valid=True,
            ambiguous=len(
                {normalize_choice_text(choices[index]) for index in marked_indices}
            )
            > 1,
            extraction_method="choice_text_after_marker",
        )

    normalized_response = normalize_choice_text(response)

    matches = _substring_choice_matches(normalized_response, choices)
    if matches:
        distinct_texts = {normalize_choice_text(choices[index]) for index in matches}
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


def _is_article_letter_match(response: str, match: re.Match[str]) -> bool:
    start, end = match.span(1)
    letter = response[start]
    if not letter.islower() or letter != "a":
        return False
    rest = response[end:].lstrip()
    return bool(rest) and rest[0].isalpha()


def _marked_text_choice_matches(
    response: str, choices: tuple[str, ...]
) -> tuple[int, ...]:
    matches = list(_TEXT_ANSWER_MARKER_RE.finditer(response))
    if not matches:
        return ()
    remainder = normalize_choice_text(response[matches[-1].end() :])
    if not remainder:
        return ()
    prefix_matches: list[tuple[int, str]] = []
    for index, choice in enumerate(choices):
        text = normalize_choice_text(choice)
        if (
            text
            and remainder.startswith(text)
            and _has_choice_boundaries(remainder, 0, len(text), text)
        ):
            prefix_matches.append((index, text))
    if not prefix_matches:
        return ()
    longest = max(len(text) for _, text in prefix_matches)
    selected_texts = {text for _, text in prefix_matches if len(text) == longest}
    if len(selected_texts) != 1:
        return ()
    selected_text = next(iter(selected_texts))
    return tuple(
        index
        for index, choice in enumerate(choices)
        if normalize_choice_text(choice) == selected_text
    )


def _substring_choice_matches(
    normalized_response: str, choices: tuple[str, ...]
) -> tuple[int, ...]:
    if not normalized_response:
        return ()
    texts_by_index: dict[int, str] = {
        index: normalize_choice_text(choice) for index, choice in enumerate(choices)
    }
    spans_by_text: dict[str, list[tuple[int, int]]] = {}
    for text in dict.fromkeys(texts_by_index.values()):
        if not text:
            continue
        spans = [
            (start, end)
            for start, end in (
                (match.start(), match.end())
                for match in re.finditer(re.escape(text), normalized_response)
            )
            if _has_choice_boundaries(normalized_response, start, end, text)
        ]
        if spans:
            spans_by_text[text] = spans
    kept_texts: set[str] = set()
    for text, spans in spans_by_text.items():
        longer_spans = [
            longer_span
            for other_text, other_spans in spans_by_text.items()
            if len(other_text) > len(text)
            for longer_span in other_spans
        ]
        if any(
            not any(
                longer_start <= start and end <= longer_end
                for longer_start, longer_end in longer_spans
            )
            for start, end in spans
        ):
            kept_texts.add(text)
    if not kept_texts:
        return ()
    return tuple(
        index
        for index, _ in sorted(
            enumerate(choices),
            key=lambda item: len(texts_by_index[item[0]]),
            reverse=True,
        )
        if texts_by_index[index] in kept_texts
    )


def _has_choice_boundaries(
    normalized_response: str, start: int, end: int, text: str
) -> bool:
    if not text:
        return False
    if text[0].isalnum() and _numeric_or_word_continuation(
        normalized_response, start - 1, outward=-1
    ):
        return False
    if text[-1].isalnum() and _numeric_or_word_continuation(
        normalized_response, end, outward=1
    ):
        return False
    return True


def _numeric_or_word_continuation(value: str, position: int, *, outward: int) -> bool:
    if position < 0 or position >= len(value):
        return False
    if value[position].isalnum():
        return True
    if value[position] not in ".,":
        return False
    further = position + outward
    return 0 <= further < len(value) and value[further].isdigit()


def _exact_choice_matches(response: str, choices: tuple[str, ...]) -> tuple[int, ...]:
    normalized_response = normalize_choice_text(response)
    if not normalized_response:
        return ()
    return tuple(
        index
        for index, choice in enumerate(choices)
        if normalized_response == normalize_choice_text(choice)
    )


def _extract_yes_no(response: str) -> VisionAnswer:
    for finder in (
        _explicit_marker_yes_no,
        _leading_yes_no,
        _terminal_line_yes_no,
        _final_statement_yes_no,
    ):
        selected = finder(response)
        if selected is not None:
            value, method = selected
            return VisionAnswer(
                raw=response,
                task_type="yes_no",
                normalized=value,
                valid=True,
                extraction_method=method,
            )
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
        normalized=None,
        valid=False,
        ambiguous=len(unique) > 1,
        extraction_method="unresolved",
    )


def _explicit_marker_yes_no(response: str) -> tuple[str, str] | None:
    matches = list(_YES_NO_EXPLICIT_RE.finditer(response))
    if not matches:
        return None
    return matches[-1].group(1).casefold(), "explicit_answer_marker"


def _leading_yes_no(response: str) -> tuple[str, str] | None:
    match = _LEADING_YES_NO_RE.match(response)
    if match is None:
        return None
    return match.group(1).casefold(), "leading_yes_no"


def _terminal_line_yes_no(response: str) -> tuple[str, str] | None:
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return None
    match = _STANDALONE_YES_NO_RE.match(lines[-1])
    if match is None:
        return None
    return match.group(1).casefold(), "terminal_yes_no_line"


def _final_statement_yes_no(response: str) -> tuple[str, str] | None:
    matches = list(_FINAL_YES_NO_STATEMENT_RE.finditer(response))
    if not matches:
        return None
    return matches[-1].group(1).casefold(), "final_yes_no_statement"


def _extract_free_form(response: str) -> VisionAnswer:
    selected = _select_free_form_answer(response)
    if selected is not None:
        candidate, method = selected
        normalized = normalize_vision_text(candidate)
        if normalized:
            return VisionAnswer(
                raw=response,
                task_type="free_form",
                normalized=normalized,
                valid=True,
                extraction_method=method,
            )
    normalized = normalize_vision_text(response)
    return VisionAnswer(
        raw=response,
        task_type="free_form",
        normalized=normalized or None,
        valid=bool(normalized),
        extraction_method="free_form_text",
    )


def _select_free_form_answer(response: str) -> tuple[str, str] | None:
    boxed = list(_BOXED_RE.finditer(response))
    if boxed:
        candidate = boxed[-1].group(1).strip()
        if normalize_vision_text(candidate):
            return candidate, "free_form_boxed"

    markers = list(_FREE_FORM_ANSWER_MARKER_RE.finditer(response))
    if markers:
        tail = response[markers[-1].end() :]
        lines = tail.splitlines()
        candidate_line = ""
        if lines:
            candidate_line = lines[0].strip()
        if not candidate_line:
            for line in lines[1:]:
                if line.strip():
                    candidate_line = line.strip()
                    break
        candidate = _free_form_candidate_from_line(candidate_line)
        if candidate and normalize_vision_text(candidate):
            return candidate, "free_form_answer_marker"

    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if lines:
        last_line = lines[-1]
        bold_spans = list(_BOLD_SPAN_RE.finditer(last_line))
        if bold_spans:
            candidate = bold_spans[-1].group(1).strip().strip("*` _")
            if normalize_vision_text(candidate):
                return candidate, "free_form_bold"
        if len(lines) > 1:
            candidate = last_line.strip("*` _")
            if normalize_vision_text(candidate):
                return candidate, "free_form_last_line"
    return None


def _free_form_candidate_from_line(line: str) -> str:
    if not line:
        return ""
    bold_prefix = re.match(r"^\s*\*\*(.+?)\*\*", line)
    if bold_prefix and bold_prefix.group(1).strip():
        return bold_prefix.group(1).strip()
    return line.lstrip("*_` \t\r").strip("*` _")


def _extract_numeric(response: str) -> VisionAnswer:
    selected = _select_numeric_answer(response)
    if selected is None:
        return VisionAnswer(
            raw=response, task_type="numeric", valid=False, extraction_method="unresolved"
        )
    value, percent, method = selected
    return VisionAnswer(
        raw=response,
        task_type="numeric",
        normalized=format(value, "f"),
        numeric_value=value,
        numeric_percent=percent,
        valid=True,
        extraction_method=method,
    )


def _select_numeric_answer(
    response: str,
) -> tuple[Decimal, bool, str] | None:
    for finder in (
        _boxed_numeric_answer,
        _explicit_marker_numeric_answer,
        _edge_line_numeric_answer,
        _highlighted_numeric_answer,
    ):
        selected = finder(response)
        if selected is not None:
            return selected
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return None
    last_line = lines[-1]
    if _PROMPT_HINT_LINE_RE.search(last_line):
        return None
    tokens = list(_iter_numeric_tokens(last_line))
    if not tokens:
        return None
    _, _, value, percent = tokens[-1]
    return value, percent, "last_numeric_token"


def _boxed_numeric_answer(response: str) -> tuple[Decimal, bool, str] | None:
    matches = list(_BOXED_RE.finditer(response))
    if not matches:
        return None
    tokens = list(_iter_numeric_tokens(matches[-1].group(1)))
    if not tokens:
        return None
    _, _, value, percent = tokens[-1]
    return value, percent, "boxed_numeric"


def _explicit_marker_numeric_answer(
    response: str,
) -> tuple[Decimal, bool, str] | None:
    matches = list(_ANSWER_MARKER_RE.finditer(response))
    for match in reversed(matches):
        rest = response[match.end() :].lstrip("* \t\r")
        first_line, _, remainder = rest.partition("\n")
        line = first_line.strip().lstrip("*:：= \t\r").strip("*` _\t\r")
        if not line:
            next_line = next(
                (item.strip() for item in remainder.splitlines() if item.strip()), ""
            )
            line = next_line.lstrip("*:：= \t\r").strip("*` _\t\r")
        if not line:
            continue
        if re.match(r"(?i)^(?:the\s+question|choices|the\s+following|format)\b", line):
            continue
        line = line[:260]
        for bold in reversed(list(_BOLD_SPAN_RE.finditer(line))):
            tokens = list(_iter_numeric_tokens(bold.group(1)))
            if len(tokens) == 1:
                _, _, value, percent = tokens[0]
                return value, percent, "explicit_answer_marker"
        copulas = list(_COPULA_NUMBER_RE.finditer(line))
        if copulas:
            parsed = _parse_numeric_token(copulas[-1].group(1))
            if parsed is not None:
                return parsed[0], parsed[1], "explicit_answer_marker"
        tokens = list(_iter_numeric_tokens(line))
        if tokens:
            _, _, value, percent = tokens[0]
            return value, percent, "explicit_answer_marker"
    return None


def _edge_line_numeric_answer(
    response: str,
) -> tuple[Decimal, bool, str] | None:
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return None
    first, last = lines[0], lines[-1]
    standalone = _standalone_line_numeric_answer(last)
    if standalone is not None:
        return standalone
    edge_order = (first,) if first == last else (first, last)
    for line in edge_order:
        bold_values = _bold_numeric_values(line)
        if bold_values:
            value, percent = bold_values[-1]
            return value, percent, "bold_answer_numeric"
    statement_order = (last,) if first == last else (last, first)
    for line in statement_order:
        selected = _line_statement_numeric_answer(line)
        if selected is not None:
            return selected
    return None


def _highlighted_numeric_answer(
    response: str,
) -> tuple[Decimal, bool, str] | None:
    selected: tuple[Decimal, bool, str] | None = None
    for raw_line in response.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        bold_values = _bold_numeric_values(line)
        if bold_values:
            value, percent = bold_values[-1]
            selected = value, percent, "bold_answer_numeric"
    return selected


def _standalone_line_numeric_answer(
    line: str,
) -> tuple[Decimal, bool, str] | None:
    stripped = line.strip("*_`$ \t\r\n")
    tokens = list(_iter_numeric_tokens(stripped))
    if len(tokens) != 1:
        return None
    start, end, value, percent = tokens[0]
    outside = re.sub(r"\s+", "", stripped[:start] + stripped[end:])
    if len(outside) > 25:
        return None
    if not re.fullmatch(
        r"[()\[\]{}<>+\-–—:：,.;/%°$€£¥]*(?:[A-Za-zµ³²°]{1,12})?[()\[\]{}<>+\-–—:：,.;/%°$€£¥]*",
        outside,
    ):
        return None
    return value, percent, "terminal_numeric_line"


def _line_statement_numeric_answer(line: str) -> tuple[Decimal, bool, str] | None:
    if not _STRONG_ANSWER_KEYWORD_RE.search(line):
        return None
    matches = list(_COPULA_NUMBER_RE.finditer(line))
    if not matches:
        return None
    parsed = _parse_numeric_token(matches[-1].group(1))
    if parsed is None:
        return None
    return parsed[0], parsed[1], "answer_statement_numeric"


def _bold_numeric_values(line: str) -> list[tuple[Decimal, bool]]:
    values: list[tuple[Decimal, bool]] = []
    for match in _BOLD_SPAN_RE.finditer(line):
        tokens = list(_iter_numeric_tokens(match.group(1)))
        if len(tokens) != 1:
            continue
        before = line[max(0, match.start() - 45) : match.start()]
        if _ANSWER_CONTEXT_BEFORE_RE.search(before) or _YEAR_CONTEXT_RE.search(before):
            _, _, value, percent = tokens[0]
            values.append((value, percent))
    return values


def _iter_numeric_tokens(text: str) -> list[tuple[int, int, Decimal, bool]]:
    tokens: list[tuple[int, int, Decimal, bool]] = []
    for match in _NUMBER_RE.finditer(text):
        parsed = _parse_numeric_token(match.group(0))
        if parsed is None:
            continue
        value, percent = parsed
        tokens.append((match.start(), match.end(), value, percent))
    return tokens


def _parse_numeric_token(raw_number: str) -> tuple[Decimal, bool] | None:
    percent = raw_number.endswith("%")
    number_text = raw_number[:-1] if percent else raw_number
    stripped = number_text.strip()
    fraction = _FRACTION_PARSE_RE.fullmatch(stripped)
    if fraction is not None:
        numerator = _parse_numeric_token(fraction.group("numerator"))
        denominator = _parse_numeric_token(fraction.group("denominator"))
        if numerator is None or denominator is None or denominator[0] == 0:
            return None
        return numerator[0] / denominator[0], percent
    times_ten = _LATEX_TIMES_TEN_PARSE_RE.fullmatch(stripped)
    if times_ten is not None:
        mantissa = _parse_numeric_token(times_ten.group("mantissa"))
        exponent = _parse_exponent(times_ten.group("exponent"))
        if mantissa is None or exponent is None:
            return None
        return mantissa[0] * (Decimal(10) ** exponent), percent
    power = _LATEX_POWER_PARSE_RE.fullmatch(stripped)
    if power is not None:
        base = _parse_numeric_token(power.group("base"))
        exponent = _parse_exponent(power.group("exponent"))
        if base is None or exponent is None:
            return None
        try:
            return base[0] ** exponent, percent
        except InvalidOperation:
            return None
    normalized = _normalize_numeric_text(stripped)
    try:
        return Decimal(normalized), percent
    except InvalidOperation:
        return None


def _parse_exponent(value: str) -> int | None:
    normalized = value.replace("−", "-").replace("－", "-")
    try:
        return int(normalized)
    except ValueError:
        return None


def _normalize_numeric_text(value: str) -> str:
    normalized = value.replace("−", "-").replace("－", "-")
    for separator in _NUMERIC_SEPARATORS:
        normalized = normalized.replace(separator, "")
    return normalized


def _reference_texts(sample: VisionSample) -> list[str]:
    value = sample.metadata.get("reference_answers")
    if isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value):
        return value
    if sample.answer is None:
        return []
    return [sample.answer]


def _decimal(value: Decimal | float | str) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))
