# ChartQA Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. Relaxed accuracy is correct samples divided by all samples. Numeric answers allow an absolute difference of at most 5% of the reference magnitude; a zero reference requires an exact numeric match. Text answers use normalized exact matching. Reports include numeric/text and human/augmented source scores.

## Task Scenarios

- `chartqa/any/relaxed_accuracy`: `chartqa.any.relaxed_accuracy.chartqa_relaxed_v1` (default).

Task guides: [chartqa](../../../../../../docs/tasks/chartqa.md).

## Input

Schema: `vision_samples_and_predictions`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Preserve metadata.answer_kind (numeric or text) and metadata.chartqa_type. Numeric samples use task_type=numeric; text and Yes/No samples use free_form.

## Output

Schema: `chartqa_relaxed_accuracy_report`. The node returns a `PipelineNodeResult`
with `accuracy`, `accuracy_100`, `numeric_accuracy`, `text_accuracy`, `source_type_scores`, `answer_kind_scores`, `invalid_predictions`, `per_sample`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/chartqa_relaxed`. Version: `v1`.

Internal stages: `prediction_alignment` → `answer_kind_normalization` → `vision_answer_extraction` → `relaxed_numeric_accuracy` → `text_exact_accuracy` → `metadata_aggregation`.

Scorers using the shared multiple-choice extractor reject ambiguous answers,
even when one candidate matches the reference. Equivalent duplicate option
text is retained without treating it as distinct conflicting answers.

## Runtime And Assets

Runtime: `in_process`. Scoring uses the base package and Python standard
library. No checkpoint, external binary, node-local environment, or model
inference is required. Select an exact pipeline from the task guide before
running `sure-eval env setup --pipeline ... --dry-run` and
`sure-eval env check --pipeline ...`.

Source Parquet conversion requires PyArrow via the `datasets` extra; this is
separate from scoring. Images and manifests are caller-owned local assets.

## Source And References

The versioned local implementation is [node.py](node.py), with metadata in
[manifest.yaml](manifest.yaml). See the task guides above for the dataset
conversion profile and protocol. This documentation describes the local
implementation; it does not assert parity with every external leaderboard
or answer-extraction backend.

## Limitations

Numeric extraction uses the last numeric token in the response; request a concise final answer to avoid selecting an unrelated trailing number. Text matching uses local Unicode, case, whitespace, and edge-punctuation normalization. This is not semantic answer judging.

Shared extraction uses deterministic rules and no semantic or LLM judge.
