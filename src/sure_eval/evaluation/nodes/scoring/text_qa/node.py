"""Normalized exact-match scoring for short text answers."""

import re


def normalize(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip().casefold())
    return re.sub(r"[^\w\s]", "", value).strip()


def score(ref: dict, text: str) -> dict:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    extracted = normalize(lines[-1] if lines else "")
    answers = ref.get("answers", [ref.get("answer")])
    if not isinstance(answers, list) or not answers or not all(isinstance(a, str) for a in answers):
        raise ValueError("QA references require nonempty answer strings")
    gold = [normalize(answer) for answer in answers]
    gold = [answer for answer in gold if answer]
    if not gold:
        raise ValueError("QA references require at least one nonempty normalized answer")
    return {"score": float(extracted in gold), "extracted": extracted or None, "gold": gold}
