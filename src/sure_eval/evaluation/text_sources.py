"""Upstream provenance for the v1 text metrics.

Each entry records the canonical dataset(s), source location, and pinning state
for a text scoring metric. This is the text-chain counterpart of the vision
chain's per-dataset conversion manifests: it makes the upstream source of a
score auditable without vendoring every dataset into the repo.

``revision`` is intentionally left empty for sources that are not pinned at the
scoring layer. Honest pinning beats a fake hash: empty means "unpinned, see the
source provider". A metric can list more than one dataset (for example a QA
route that accepts LongBench and TriviaQA inputs); the entry keeps them all so
a report can never silently claim a single upstream.
"""

from __future__ import annotations

from typing import Any

TEXT_SOURCES: dict[str, dict[str, Any]] = {
    "numeric_exact_match": {
        "metric": "numeric_exact_match",
        "dataset": "GSM8K",
        "split": "test",
        "source_url": "https://github.com/openai/grade-school-math",
        "source_path": "grade_school_math/data/test.jsonl",
        "revision": "",
        "license": "MIT",
        "notes": "1319 test problems; the completeness profile pins the total.",
    },
    "multiple_choice_accuracy": {
        "metric": "multiple_choice_accuracy",
        "dataset": "C-Eval / MMLU-Pro",
        "split": "see upstream",
        "source_url": "https://huggingface.co/datasets/ceval/ceval-exam",
        "source_path": "",
        "revision": "",
        "license": "see upstream",
        "notes": "Multi-source route; pin per dataset in a conversion manifest.",
    },
    "ifeval_strict": {
        "metric": "ifeval_strict",
        "dataset": "IFEval",
        "split": "input_data.jsonl",
        "source_url": "https://github.com/google-research/google-research/tree/master/instruction_following_eval",
        "source_path": "instruction_following_eval/data/input_data.jsonl",
        "revision": "",
        "license": "Apache-2.0",
        "notes": "Scored by the pinned Google strict/loose instruction checks.",
    },
    "paragraph_retrieval": {
        "metric": "paragraph_retrieval",
        "dataset": "LongBench passage_retrieval_en",
        "split": "test",
        "source_url": "https://github.com/THUDM/LongBench",
        "source_path": "LongBench/passage_retrieval_eng.jsonl",
        "revision": "",
        "license": "see upstream",
        "notes": "Reference answers use the 'Paragraph N' format.",
    },
    "exact_match": {
        "metric": "exact_match",
        "dataset": "LongBench MultiFieldQA-en / TriviaQA",
        "split": "test",
        "source_url": "https://github.com/THUDM/LongBench",
        "source_path": "LongBench/multifieldqa_en.jsonl",
        "revision": "",
        "license": "see upstream",
        "notes": "Alias-match QA; accepts a list of answers or one answer.",
    },
    "accuracy": {
        "metric": "accuracy",
        "dataset": "LongBench TREC / LSHT",
        "split": "test",
        "source_url": "https://github.com/THUDM/LongBench",
        "source_path": "LongBench/trec.jsonl",
        "revision": "",
        "license": "see upstream",
        "notes": "Single-label classification with a per-sample class inventory.",
    },
    "rouge_l": {
        "metric": "rouge_l",
        "dataset": "LongBench Multi-News / GovReport / SAMSum",
        "split": "test",
        "source_url": "https://github.com/THUDM/LongBench",
        "source_path": "LongBench/multi_news.jsonl",
        "revision": "",
        "license": "see upstream",
        "notes": "ROUGE-L over case-folded alphanumeric runs and CJK characters.",
    },
}


def upstream_sources(metric: str) -> dict[str, Any]:
    """Return the provenance record(s) for a metric, keyed by metric name.

    Empty dict when the metric is unknown, so a summary can add the field
    unconditionally without inventing a source.
    """

    record = TEXT_SOURCES.get(metric)
    return {metric: record} if record else {}
