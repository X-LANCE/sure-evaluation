# MMBench Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. Circular accuracy is the fraction of complete groups whose rounds are all correct. Round accuracy over all samples and category breakdowns are also reported. Incomplete groups are excluded from the main denominator and listed in diagnostics.

## Task Scenarios

- `mmbench/any/circular_accuracy`: `mmbench.any.circular_accuracy.conversion_vision_mmbench_en_dev_v2.mmbench_circular_v2` (default).

Task guides: [mmbench](../../../../../../docs/tasks/mmbench.md).

## Input

Schema: `vision_samples_predictions_and_groups`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`, plus `groups_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Samples use task_type=multiple_choice. Also provide groups_jsonl: each group has group_id, sample_ids, complete, round_count, and expected_round_count. Keep the converter-generated groups.jsonl with its matching samples.jsonl.

## Output

Schema: `mmbench_circular_accuracy_report`. The node returns a `PipelineNodeResult`
with `circular_accuracy`, `round_accuracy`, `category_scores`, `incomplete_group_ids`, `per_group`, `per_sample`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/mmbench_circular`. Version: `v2`.

Internal stages: `prediction_alignment` → `vision_answer_extraction` → `round_accuracy` → `complete_group_filtering` → `circular_group_accuracy` → `category_aggregation`.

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

The converter preserves published rounds, recognizes the three-round fixed meta-option pattern, and marks unresolved incomplete groups. No missing rounds are synthesized. Answer extraction uses local rules, without an LLM judge.

Shared extraction uses deterministic rules and no semantic or LLM judge.
