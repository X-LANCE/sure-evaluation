"""Exact label scoring for text classification predictions."""

import re


def _label(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    value = lines[-1] if lines else ""
    value = re.sub(r"^(?:answer|label|class)\s*[:：]\s*", "", value, flags=re.IGNORECASE)
    return value.strip().strip("`*#").strip().casefold()


def score(ref: dict, text: str) -> dict:
    extracted = _label(text)
    if not isinstance(ref.get("label"), str) or not ref["label"].strip():
        raise ValueError("Classification references require a nonempty label")
    gold = ref["label"].strip().casefold()
    return {"score": float(extracted == gold), "extracted": extracted or None, "gold": gold}
