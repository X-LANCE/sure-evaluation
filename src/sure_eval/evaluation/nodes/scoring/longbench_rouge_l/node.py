"""ROUGE-L wrapper adapted from the pinned LongBench evaluator (MIT).

Copyright (c) 2023 THU-KEG & Zhipu AI. See LICENSE.longbench.
"""

from importlib.metadata import PackageNotFoundError, version

NODE_ID = "scoring/longbench_rouge_l"
NODE_VERSION = "v1"
SOURCE_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
ROUGE_VERSION = "1.0.1"
PROFILES = ("multi_news", "gov_report", "samsum")


def _load_rouge():
    try:
        installed_version = version("rouge")
    except PackageNotFoundError as exc:
        raise RuntimeError("LongBench ROUGE-L requires rouge==1.0.1; install sure-evaluation[longbench]") from exc
    if installed_version != ROUGE_VERSION:
        raise RuntimeError(f"LongBench ROUGE-L requires rouge=={ROUGE_VERSION}, found {installed_version}")
    from rouge import Rouge

    return Rouge()


def _rouge_score(rouge, prediction: str, reference: str) -> float:
    # Match upstream's handling of scorer failures (including empty inputs).
    # Loading and validating the optional dependency happens outside this block.
    try:
        return float(rouge.get_scores([prediction], [reference], avg=True)["rouge-l"]["f"])
    except Exception:
        return 0.0


def score(ref: dict, text: str, *, profile: str) -> dict:
    """Score a raw summary with upstream profile preprocessing and ROUGE-L."""
    if profile not in PROFILES:
        raise ValueError(f"Unsupported LongBench ROUGE-L profile: {profile!r}")
    if not isinstance(text, str):
        raise ValueError("LongBench summary prediction must be a string")
    answers = ref.get("answers")
    if (not isinstance(answers, list) or not answers
            or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
        raise ValueError("LongBench summaries require a nonempty list of reference strings in answers")
    rouge = _load_rouge()
    prediction = text.lstrip("\n").split("\n")[0] if profile == "samsum" else text
    scores = [_rouge_score(rouge, prediction, answer) for answer in answers]
    return {
        "score": max(scores),
        "profile": profile,
        "processed_prediction": prediction,
        "reference_scores": scores,
        "upstream_revision": SOURCE_REVISION,
        "rouge_version": ROUGE_VERSION,
    }
