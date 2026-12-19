# DocVQA Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. For each sample, compute 1 - Levenshtein distance / max(prediction length, reference length) for every normalized reference, set similarities below 0.5 to zero, and take the maximum. ANLS is the mean across samples; exact accuracy and question-type scores are also reported.

## Task Scenarios

- `docvqa/any/anls`: `docvqa.any.anls.conversion_vision_docvqa_validation_v1.docvqa_anls_v2` (default).

Task guides: [docvqa](../../../../../../docs/tasks/docvqa.md).

## Input

Schema: `vision_samples_and_predictions`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Samples use task_type=free_form and metadata.reference_answers; answer is the fallback reference. metadata.question_types is a list used for breakdowns.

## Output

Schema: `docvqa_anls_report`. The node returns a `PipelineNodeResult`
with `anls`, `exact_accuracy`, `threshold`, `question_type_scores`, `per_sample`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/docvqa_anls`. Version: `v2`.

Internal stages: `prediction_alignment` → `multi_reference_normalization` → `normalized_levenshtein` → `thresholding` → `question_type_aggregation`.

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

Empty predictions score zero. The scorer compares the entire normalized response, so model adapters should request a concise answer. This profile covers DocVQA validation, not other document-QA datasets.

Shared extraction uses deterministic rules and no semantic or LLM judge.
