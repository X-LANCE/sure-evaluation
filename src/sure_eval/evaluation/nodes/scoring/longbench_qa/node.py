"""English QA F1 adapted from the pinned LongBench evaluator (MIT).

Copyright (c) 2023 THU-KEG & Zhipu AI. See LICENSE.longbench.
"""

from collections import Counter
import re
import string

NODE_ID = "scoring/longbench_qa"
NODE_VERSION = "v1"
SOURCE_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
PROFILES = ("multifieldqa_en", "triviaqa")


def normalize_answer(value: str) -> str:
    """Apply upstream lowercase, punctuation, article and whitespace rules."""
    value = "".join(character for character in value.lower() if character not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def _f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def score(ref: dict, text: str, *, profile: str) -> dict:
    """Score raw response text using the selected immutable dataset profile."""
    if profile not in PROFILES:
        raise ValueError(f"Unsupported LongBench QA profile: {profile!r}")
    if not isinstance(text, str):
        raise ValueError("LongBench QA prediction must be a string")
    answers = ref.get("answers")
    if (not isinstance(answers, list) or not answers
            or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
        raise ValueError("LongBench QA references require a nonempty list of answer strings")
    prediction = text.lstrip("\n").split("\n")[0] if profile == "triviaqa" else text
    scores = [_f1(prediction, answer) for answer in answers]
    return {
        "score": max(scores),
        "profile": profile,
        "processed_prediction": prediction,
        "reference_scores": scores,
        "upstream_revision": SOURCE_REVISION,
    }
