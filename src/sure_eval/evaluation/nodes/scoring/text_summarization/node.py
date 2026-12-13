"""Deterministic token-level ROUGE-L F1 scoring."""

import re


def _tokens(value: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", value.casefold())


def _lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, 1):
            current.append(previous[index - 1] + 1 if token == other else max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def score(ref: dict, text: str) -> dict:
    reference = ref.get("summary")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Summarization references require a nonempty summary string")
    if not isinstance(text, str):
        raise ValueError("Summarization predictions must be strings")
    hypothesis_tokens = _tokens(text)
    reference_tokens = _tokens(reference)
    lcs = _lcs_length(hypothesis_tokens, reference_tokens)
    precision = lcs / len(hypothesis_tokens) if hypothesis_tokens else 0.0
    recall = lcs / len(reference_tokens) if reference_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"score": f1, "rouge_l_f1": f1, "lcs": lcs, "reference_tokens": len(reference_tokens), "prediction_tokens": len(hypothesis_tokens)}
