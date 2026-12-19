# OCRBench Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. The score is the fraction of samples for which any normalized reference occurs in the response. Primary normalization applies Unicode NFKC, case folding, and whitespace collapsing; guarded fallbacks handle punctuation/whitespace differences (thousands separators, markdown, non-operator punctuation) and math/LaTeX spacing for sufficiently long references while preserving operators, math/code characters, decimal points, digit-group separators, and numeric colons. score_100 is also reported, with source-dataset and question-type breakdowns.

## Task Scenarios

- `ocrbench/any/ocrbench_score`: `ocrbench.any.ocrbench_score.conversion_vision_ocrbench_test_v1.ocrbench_score_v2` (default).

Task guides: [ocrbench](../../../../../../docs/tasks/ocrbench.md).

## Input

Schema: `vision_samples_and_predictions`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Samples use task_type=free_form and metadata.reference_answers; answer is the fallback reference. metadata.source_dataset and metadata.question_type supply breakdowns.

## Output

Schema: `ocrbench_score_report`. The node returns a `PipelineNodeResult`
with `score`, `score_100`, `dataset_scores`, `question_type_scores`, `per_sample`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/ocrbench_score`. Version: `v2`.

Internal stages: `prediction_alignment` → `multi_reference_normalization` → `substring_match` → `dataset_aggregation`.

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

This route implements the local OCRBench v1 substring protocol. The primary score is a fraction, not a raw benchmark point sum; it does not provide an OCRBench v2 scorer. Fallback matching is restricted to references with at least three alphanumeric characters, does not remove decimal points, and preserves operators and math/code punctuation, limiting overly loose partial matches.

Shared extraction uses deterministic rules and no semantic or LLM judge.
