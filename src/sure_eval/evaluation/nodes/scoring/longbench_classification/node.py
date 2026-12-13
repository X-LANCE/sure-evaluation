"""Classification credit adapted from the pinned LongBench evaluator (MIT).

Copyright (c) 2023 THU-KEG & Zhipu AI. See LICENSE.longbench.
"""

NODE_ID = "scoring/longbench_classification"
NODE_VERSION = "v1"
SOURCE_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
PROFILES = ("trec", "lsht")


def _classification_score(prediction: str, reference: str, classes: list[str]) -> float:
    matches = [class_name for class_name in classes if class_name in prediction]
    # Preserve upstream's ordered, in-place removal semantics exactly. A set
    # comprehension or iteration over a copy changes some nested-class cases.
    for match in matches:
        if match in reference and match != reference:
            matches.remove(match)
    return 1.0 / len(matches) if reference in matches else 0.0


def score(ref: dict, text: str, *, profile: str) -> dict:
    """Score raw TREC/LSHT response text against its complete label inventory."""
    if profile not in PROFILES:
        raise ValueError(f"Unsupported LongBench classification profile: {profile!r}")
    if not isinstance(text, str):
        raise ValueError("LongBench classification prediction must be a string")
    answers = ref.get("answers")
    if (not isinstance(answers, list) or not answers
            or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
        raise ValueError("LongBench classification references require a nonempty list of answer strings")
    classes = ref.get("all_classes")
    if (not isinstance(classes, list) or not classes
            or any(not isinstance(label, str) or not label.strip() for label in classes)):
        raise ValueError("LongBench classification requires a nonempty all_classes string list")
    if len(set(classes)) != len(classes):
        raise ValueError("LongBench all_classes must contain unique labels")
    if any(answer not in classes for answer in answers):
        raise ValueError("LongBench reference answers must belong to all_classes")
    prediction = text.lstrip("\n").split("\n")[0]
    scores = [_classification_score(prediction, answer, classes) for answer in answers]
    return {
        "score": max(scores),
        "profile": profile,
        "processed_prediction": prediction,
        "reference_scores": scores,
        "upstream_revision": SOURCE_REVISION,
    }
