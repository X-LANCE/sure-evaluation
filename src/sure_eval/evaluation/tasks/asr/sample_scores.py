"""Write per-utterance ASR statistics without re-running scoring."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import TextIO

from sure_eval.evaluation.core.key_text import iter_key_text_rows
from sure_eval.evaluation.core.types import EditSampleCallback, ScoredUtterance
from sure_eval.evaluation.nodes.scoring.streaming_rtf import TimingBundle

SAMPLE_SCORES_FILENAME = "sample_scores.jsonl"
_JSON_LINE_ESCAPES = str.maketrans(
    {
        "\u0085": "\\u0085",
        "\u2028": "\\u2028",
        "\u2029": "\\u2029",
    }
)


def json_line(value: object) -> str:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False).translate(_JSON_LINE_ESCAPES) + "\n"
    )


def edit_sample_writer(
    output: TextIO,
    metric: str,
    pipeline_id: str,
    ref_file: str,
    hyp_file: str,
    *,
    allow_legacy_whitespace: bool = False,
) -> EditSampleCallback:
    references: dict[str, deque[str]] = defaultdict(deque)
    for key, text in iter_key_text_rows(ref_file, allow_legacy_whitespace=allow_legacy_whitespace):
        references[key].append(text)
    hypotheses = dict(iter_key_text_rows(hyp_file, allow_legacy_whitespace=allow_legacy_whitespace))

    def write(utterance: ScoredUtterance) -> None:
        queue = references.get(utterance.key)
        if not queue:
            raise ValueError(
                "ASR_KEY_ALIGNMENT_UNSAFE: sample reference occurrence is missing "
                f"for key={utterance.key!r} at ref_index={utterance.ref_index}"
            )
        reference = queue.popleft()
        hypothesis = hypotheses.get(utterance.key, "")
        row = {
            "ref_index": utterance.ref_index,
            "key": utterance.key,
            "metric": metric,
            "pipeline_id": pipeline_id,
            "score": utterance.score,
            "reference": reference,
            "hypothesis": hypothesis,
            "normalized_reference": utterance.normalized_reference,
            "normalized_hypothesis": utterance.normalized_hypothesis,
            "hyp_missing": utterance.key not in hypotheses,
            "sentence_error": utterance.sentence_error,
            "details": utterance.counts,
        }
        output.write(json_line(row))

    return write


def write_rtf_samples(output: TextIO, bundle: TimingBundle) -> None:
    for timing in bundle.rows:
        row = {
            "key": timing.key,
            "metric": "rtf",
            "score": timing.rtf,
            "details": {
                "audio_seconds": timing.audio_seconds,
                "total_compute_s": timing.total_compute_s,
            },
        }
        output.write(json_line(row))
