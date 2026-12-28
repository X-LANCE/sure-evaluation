"""Strict final-line numeric exact match for GSM8K generation."""

import re
from decimal import Decimal, InvalidOperation
from sure_eval.evaluation.text_verifier import read_rows as read_rows, scored_items

# Ported from the vision chain's ``vision_answers`` numeric parser so the two
# chains accept the same answer spellings (LaTeX fractions, scientific notation,
# LaTeX powers, Unicode minus, and the same thousand separators). The public
# ``normalize`` keeps the original full-token contract: the whole string must be
# a single number, otherwise it returns ``None``.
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


def _normalize_numeric_text(value):
    normalized = value.replace("−", "-").replace("－", "-")
    for separator in _NUMERIC_SEPARATORS:
        normalized = normalized.replace(separator, "")
    return normalized


def _parse_exponent(value):
    normalized = value.replace("−", "-").replace("－", "-")
    try:
        return int(normalized)
    except ValueError:
        return None


def _parse_numeric_token(raw_number):
    """Return ``(Decimal, percent_flag)`` for one numeric token, or ``None``."""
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


def normalize(value):
    parsed = _parse_numeric_token(value.strip())
    if parsed is None:
        return None
    number, percent = parsed
    # Percent is treated semantically (50% == 0.5), matching the vision chain.
    return number / 100 if percent else number


def score_item(ref, text):
    gold = normalize(ref["answer"])
    if gold is None:
        raise ValueError(f"Invalid gold number: {ref['instance_id']}")
    line = text.splitlines()[-1].strip() if text else ""
    result = normalize(line.removeprefix("####").strip())
    return {"gold": str(gold), "extracted": str(result) if result is not None else None, "correct": result == gold}


def score(ref_file, hyp_file):
    return scored_items(ref_file, hyp_file, "numeric_exact_match", score_item)
