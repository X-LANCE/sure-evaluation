"""Per-utterance edit-count accounting and SER derivation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sure_eval.evaluation.core.types import EditSampleCallback, ScoredUtterance

COUNT_KEYS = ("all", "cor", "sub", "del", "ins")


@dataclass
class AsrStatisticsAccumulator:
    """Collect the same per-utterance counts that produced the corpus score."""

    on_sample: EditSampleCallback | None = None
    num_sentences: int = 0
    sentence_errors: int = 0
    totals: dict[str, int] = field(default_factory=lambda: {name: 0 for name in COUNT_KEYS})

    def observe(
        self,
        key: str,
        normalized_reference: str,
        normalized_hypothesis: str,
        counts: dict[str, int],
    ) -> ScoredUtterance:
        validated = validate_counts(counts)
        errors = validated["sub"] + validated["del"] + validated["ins"]
        score = errors / validated["all"] if validated["all"] > 0 else None
        utterance = ScoredUtterance(
            ref_index=self.num_sentences,
            key=str(key),
            normalized_reference=str(normalized_reference),
            normalized_hypothesis=str(normalized_hypothesis),
            counts=validated,
            score=score,
            sentence_error=errors > 0,
        )
        self.num_sentences += 1
        self.sentence_errors += 1 if utterance.sentence_error else 0
        for name in COUNT_KEYS:
            self.totals[name] += validated[name]
        if self.on_sample is not None:
            self.on_sample(utterance)
        return utterance

    def result_fields(self) -> dict[str, Any]:
        return statistics_fields(
            num_sentences=self.num_sentences,
            sentence_errors=self.sentence_errors,
        )

    def derived_metrics(self) -> dict[str, Any]:
        ser = self.result_fields()["ser"]
        return {
            "ser": {
                "score": ser,
                "sentence_errors": self.sentence_errors,
                "num_sentences": self.num_sentences,
                "unit": "fraction",
                "higher_is_better": False,
                "source": "engine_report",
                "definition": (
                    "utterances with sub+del+ins>0 divided by scored reference utterances"
                ),
            }
        }


def statistics_fields(*, num_sentences: int, sentence_errors: int) -> dict[str, Any]:
    if num_sentences < 0 or sentence_errors < 0 or sentence_errors > num_sentences:
        raise ValueError(
            f"invalid SER counts: sentence_errors={sentence_errors}, num_sentences={num_sentences}"
        )
    ser = sentence_errors / num_sentences if num_sentences > 0 else None
    return {
        "num_sentences": num_sentences,
        "sentence_errors": sentence_errors,
        "ser": ser,
        "ser_percent": ser * 100.0 if ser is not None else None,
    }


def validate_counts(counts: dict[str, int]) -> dict[str, int]:
    if not isinstance(counts, dict):
        raise TypeError("edit counts must be a mapping")
    out: dict[str, int] = {}
    for name in COUNT_KEYS:
        value = counts.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"edit count {name!r} must be a non-negative integer")
        out[name] = value
    if out["all"] != out["cor"] + out["sub"] + out["del"]:
        raise ValueError(
            "edit counts violate all == cor + sub + del: "
            f"all={out['all']} cor={out['cor']} sub={out['sub']} del={out['del']}"
        )
    return out
