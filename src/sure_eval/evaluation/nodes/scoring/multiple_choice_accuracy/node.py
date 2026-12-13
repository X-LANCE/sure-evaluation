import re


ANSWER_LABEL = re.compile(
    r"^(?:(?:thus|therefore|hence)[,:]?\s*)?"
    r"(?:\*\*)?(?:(?:the\s+)?(?:(?:correct|final)\s+)?(?:answer|option)\b\s*(?:is\s+)?|"
    r"(?:所以|因此|故)?[，,\s]*(?:正确答案|最终答案|答案|正确选项)\s*[为是]?\s*(?:选项)?)"
    r"[:：\s]*(?:\*\*\s+)?",
    re.IGNORECASE,
)
WRAPPERS = (("**", "**"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"),
            (r"\boxed{", "}"), (r"\text{", "}"), (r"\mathrm{", "}"), ("(", ")"))


def formatted_choice(text, choices):
    lines = text.rstrip().splitlines()
    # A display equation can put its closing delimiter on a separate line.
    if len(lines) >= 3 and (lines[-3].strip(), lines[-1].strip()) in {("$$", "$$"), (r"\[", r"\]")}:
        lines.pop()
    if not lines:
        return None
    value = lines[-1].strip().rstrip(".。").strip()
    value = re.sub(r"^(?:#{1,6}\s+)?(?:\u2705\s*)?", "", value)
    while value:
        labelled = ANSWER_LABEL.sub("", value, count=1)
        if labelled != value:
            value = labelled.strip()
            continue
        for left, right in WRAPPERS:
            if value.startswith(left) and value.endswith(right):
                value = value[len(left):-len(right)].strip()
                break
        else:
            break
    return value if len(value) == 1 and value in choices else None


def score(ref, text):
    choices = ref["choices"]
    if ref["answer"] not in list(choices):
        raise ValueError("Reference letter outside choice set")
    last = text.splitlines()[-1].strip() if text else ""
    match = re.fullmatch(r"([A-Z])", last)
    extracted = match[1] if match and match[1] in choices else None
    formatted = formatted_choice(text, choices)
    return {"score": float(extracted == ref["answer"]), "extracted": extracted, "gold": ref["answer"],
            "formatted_extracted": formatted, "formatted_correct": formatted == ref["answer"]}
