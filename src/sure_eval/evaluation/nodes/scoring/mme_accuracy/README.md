# MME Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. ACC is the fraction of correct questions. ACC+ is the fraction of pairs for which both questions are correct. Both metrics are reported on every run; the selected metric determines report.score.

## Task Scenarios

- `mme/any/acc`: `mme.any.acc.conversion_vision_mme_test_v1.mme_accuracy_v2` (default).
- `mme/any/acc_plus`: `mme.any.acc_plus.conversion_vision_mme_test_v1.mme_accuracy_v2` (default).

Task guides: [mme](../../../../../../docs/tasks/mme.md).

## Input

Schema: `vision_samples_and_predictions`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Samples use task_type=yes_no and metadata.category, metadata.pair_id, and metadata.pair_position (0 or 1). Every pair must contain exactly two samples with positions 0 and 1.

## Output

Schema: `mme_accuracy_report`. The node returns a `PipelineNodeResult`
with `acc`, `acc_plus`, `category_scores`, `per_sample`, `per_group`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/mme_accuracy`. Version: `v2`.

Internal stages: `prediction_alignment` → `vision_answer_extraction` → `single_question_accuracy` → `paired_question_accuracy` → `category_aggregation`.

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

Responses containing both Yes and No are invalid. Scores are fractions, not the category-summed MME leaderboard point total.

Shared extraction uses deterministic rules and no semantic or LLM judge.
