import re

# English branch is kept byte-for-byte consistent with answer_extraction._ANSWER_MARKER
# (plus an optional "letter" suffix), and the Chinese branch mirrors the v1 label set so
# formatted_choice and extract_final_answer no longer disagree about what counts as an
# answer marker.
ANSWER_LABEL = re.compile(
    r"""^\s*(?:\*\*|__|`)?\s*
    (?:
        (?:so|therefore|hence|thus)[,:]?\s+
    )?
    (?:
        (?:the\s+|my\s+|our\s+)?
        (?:correct\s+|final\s+|right\s+|best\s+|expected\s+|true\s+)?
        (?:answer|option|label)(?:\s+letter\b)?
        (?:\s+is\b)?
        \s*[:：]?\s*
        |
        (?:所以|因此|故)?[，,、\s]*
        (?:正确答案|最终答案|答案|正确选项|正确项)\s*[为是]?\s*(?:选项|字母)?
        \s*[:：]?\s*
    )
    (?:\*\*|__|`)?
    \s*
    """,
    re.IGNORECASE | re.VERBOSE,
)

WRAPPERS = (("**", "**"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"),
            (r"\boxed{", "}"), (r"\text{", "}"), (r"\mathrm{", "}"), ("(", ")"))
# Unpaired trailing markers left after an answer label consumes the leading half of a
# symmetric wrapper (e.g. "**Final Answer: J**" -> "J**").
_TRAILING_MARKERS = ("**", "`", "$")

# Numbered options ("2", "(3)", "2.", "选项2", "Option 2") map onto the choice
# letters so models that answer by position instead of letter are still scored.
# Ported from the vision chain's ``_LEADING_NUMBER_OPTION_RE``.
_NUMBER_OPTION_RE = re.compile(r"^\s*\(?(\d{1,2})\)?(?:[.):、：](?!\d)|$)")
_NUMBERED_OPTION_PREFIX_RE = re.compile(r"^\s*(?:选项|option)\s*(\d{1,2})\b", re.IGNORECASE)


def _strip_value(value):
    value = value.strip()
    value = re.sub(r"^(?:#{1,6}\s+)?(?:\u2705\s*)?", "", value)
    value = value.rstrip(".。").strip()
    while value:
        labelled = ANSWER_LABEL.sub("", value, count=1)
        if labelled != value:
            value = labelled.strip()
            continue
        for left, right in WRAPPERS:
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
    return value.rstrip(".。").strip()


def _single_letter(value, choices):
    value = value.strip()
    if len(value) == 1 and value in choices:
        return value
    if len(value) > 1:
        # Accept "D. 合同的当事人" / "A. 60" / "A: 60" / "A 60" while rejecting
        # ambiguous multi-option lines such as "A, B", "A、B", "B or C".
        head = re.match(r"^([A-Z])(?:[.\u3002:\uff1a]\s*\S|\s\d)", value)
        if head and head.group(1) in choices:
            return head.group(1)
    return None


def _numbered_choice(value, choices):
    """Map a numbered option ("2", "2.", "(3)", "选项2", "Option 2") to a letter."""
    value = value.strip()
    match = _NUMBER_OPTION_RE.match(value) or _NUMBERED_OPTION_PREFIX_RE.match(value)
    if not match:
        return None
    option_number = int(match.group(1))
    if 1 <= option_number <= len(choices):
        return choices[option_number - 1]
    return None


def formatted_choice(text, choices):
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # Drop markdown code-fence lines so an answer fenced as ```A``` is still found.
    lines = [line for line in lines if not re.fullmatch(r"```[a-zA-Z0-9_+-]*", line)]
    if not lines:
        return None
    # A display equation can put its closing delimiter on a separate line; in that case
    # the answer sits on the line before the closing delimiter.
    if len(lines) >= 2 and lines[-1] in ("$$", r"\]"):
        primary = [lines[-2]]
    else:
        primary = [lines[-1]]
    for value in primary:
        letter = _single_letter(_strip_value(value), choices)
        if letter:
            return letter
        numbered = _numbered_choice(_strip_value(value), choices)
        if numbered:
            return numbered
    # Fallback: walk backwards looking for an explicit answer label, so a trailing
    # explanation after "The correct answer is F. ..." is still recovered. A bare single
    # letter without a label is intentionally not treated as an answer here.
    for line in reversed(lines):
        if ANSWER_LABEL.match(line):
            letter = _single_letter(_strip_value(line), choices)
            if letter:
                return letter
            numbered = _numbered_choice(_strip_value(line), choices)
            if numbered:
                return numbered
    return None


def score(ref, text):
    choices = ref["choices"]
    if ref["answer"] not in list(choices):
        raise ValueError("Reference letter outside choice set")
    last = text.splitlines()[-1].strip() if text else ""
    match = re.fullmatch(r"([A-Z])", last)
    extracted = match[1] if match and match[1] in choices else None
    formatted = formatted_choice(text, choices)
    # Headline score uses the lenient formatted extraction; `extracted` is kept as the
    # strict signal so the verifier can still distinguish strict_correct from
    # correct_with_formatting.
    return {"score": float(formatted == ref["answer"]), "extracted": extracted, "gold": ref["answer"],
            "formatted_extracted": formatted, "formatted_correct": formatted == ref["answer"]}
