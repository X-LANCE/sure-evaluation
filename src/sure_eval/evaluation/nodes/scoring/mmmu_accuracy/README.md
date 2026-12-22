# MMMU Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. Accuracy is correct samples divided by all samples. Reports include domain, subject, and question-type accuracy.

## Task Scenarios

- `mmmu/any/accuracy`: `mmmu.any.accuracy.conversion_vision_mmmu_validation_v1.mmmu_accuracy_v2` (default).

Task guides: [mmmu](../../../../../../docs/tasks/mmmu.md).

## Input

Schema: `vision_samples_and_predictions`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Samples retain ordered images and metadata.subject. Multiple-choice samples need choices; open-ended samples use the converted free_form type. metadata.question_type supplies question-type breakdowns.

## Output

Schema: `mmmu_accuracy_report`. The node returns a `PipelineNodeResult`
with `accuracy`, `domain_scores`, `subject_scores`, `question_type_scores`, `open_answer_policy`, `invalid_predictions`, `per_sample`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/mmmu_accuracy`. Version: `v2`.

Internal stages: `prediction_alignment` → `vision_answer_extraction` → `overall_accuracy` → `subject_aggregation` → `domain_aggregation` → `question_type_aggregation`.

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

Multiple-choice answer extraction uses local rules. Open-ended responses use the MMMU official `parse_open_response` / `eval_open` parser (numeric candidates rounded to two decimals, lowercase substring matching against references, list-valued references supported); it does not implement semantic judging beyond the official rule.

Shared extraction uses deterministic rules and no semantic or LLM judge.
