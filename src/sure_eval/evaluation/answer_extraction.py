"""Deterministic final-answer extraction for reasoning-protocol predictions."""
import re

__all__ = ["extract_final_answer"]

_WRAPPERS = (("**", "**"), ("__", "__"), ("`", "`"), ("$", "$"), ('"', '"'),
             ("'", "'"), ("(", ")"), ("[", "]"), ("{", "}"))
_TRAILING = "。.,，!！?？;；:："

_ANSWER_MARKER = re.compile(
    r"""^\s*(?:\*\*|__|`)?\s*
    (?:
        (?:so|therefore|hence|thus)[,:]?\s+
    )?
    (?:the\s+|my\s+|our\s+)?
    (?:correct\s+|final\s+|right\s+|best\s+|expected\s+|true\s+)?
    (?:answer|option|label)
    (?:\s+is\b)?
    \s*[:：]?\s*
    (?:\*\*|__|`)?
    \s*
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _nonempty_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


# Unpaired trailing markers left behind when an answer marker consumes the leading
# half of a symmetric wrapper (e.g. "**Final Answer: J**" -> "J**").
_TRAILING_MARKERS = ("**", "`", "$")


def _clean(value):
    value = value.strip()
    while True:
        for left, right in _WRAPPERS:
            if (value.startswith(left) and value.endswith(right)
                    and len(value) >= len(left) + len(right)):
                value = value[len(left):-len(right)].strip()
                break
        else:
            break
    changed = True
    while changed:
        changed = False
        for marker in _TRAILING_MARKERS:
            if value.endswith(marker) and not value.startswith(marker):
                value = value[:-len(marker)].strip()
                changed = True
    return value.rstrip(_TRAILING).strip()


def _last_boxed(text):
    best = None
    start = 0
    marker = r"\boxed{"
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            break
        brace = idx + len(marker)
        depth = 1
        end = brace
        while end < len(text) and depth:
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            end += 1
        if depth == 0:
            best = text[brace:end - 1]
        start = idx + 1
    return best


def _marker_content(line):
    match = _ANSWER_MARKER.match(line)
    if not match:
        return None
    return line[match.end():].strip()


def extract_final_answer(raw):
    """Return (answer, method) where method is boxed/answer_marker/final_line/None."""
    if not raw or not raw.strip():
        return None, None
    boxed = _last_boxed(raw)
    if boxed:
        cleaned = _clean(boxed)
        if cleaned:
            return cleaned, "boxed"
    lines = _nonempty_lines(raw)
    for line in reversed(lines):
        content = _marker_content(line)
        if content:
            cleaned = _clean(content)
            if cleaned:
                return cleaned, "answer_marker"
    last = _clean(lines[-1])
    if last:
        return last, "final_line"
    return None, None
