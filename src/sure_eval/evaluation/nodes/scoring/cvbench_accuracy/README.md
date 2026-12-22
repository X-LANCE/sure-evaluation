# CV-Bench Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. The primary score is the unweighted mean of per-source accuracy for ADE20K and COCO, rather than sample-weighted overall accuracy. Reports retain overall accuracy and Count/Relation task scores.

The primary score is source macro accuracy. With the converted 3D profile there is one source, Omni3D, so this equals its accuracy. Reports retain overall accuracy and Depth/Distance task scores.

## Task Scenarios

- `cvbench_2d/any/accuracy`: `cvbench_2d.any.accuracy.conversion_vision_cvbench_2d_v1.cvbench_accuracy_v2` (default).
- `cvbench_3d/any/accuracy`: `cvbench_3d.any.accuracy.conversion_vision_cvbench_3d_v1.cvbench_accuracy_v2` (default).

Task guides: [cvbench_2d](../../../../../../docs/tasks/cvbench_2d.md), [cvbench_3d](../../../../../../docs/tasks/cvbench_3d.md).

## Input

Schema: `vision_samples_and_predictions`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Samples use dataset=CV-Bench-2D, task_type=multiple_choice, and metadata.dimension=2D. metadata.source and metadata.task are required.

Samples use dataset=CV-Bench-3D, task_type=multiple_choice, and metadata.dimension=3D. metadata.source and metadata.task are required.

## Output

Schema: `cvbench_accuracy_report`. The node returns a `PipelineNodeResult`
with `accuracy`, `source_macro_accuracy`, `source_scores`, `task_scores`, `per_sample`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/cvbench_accuracy`. Version: `v2`.

Internal stages: `prediction_alignment` → `vision_answer_extraction` → `overall_accuracy` → `source_aggregation` → `task_aggregation`.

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

The source macro averages sources present in the input. Use the full converted 2D profile with both ADE20K and COCO for benchmark comparisons.

Use the converted Omni3D profile for benchmark comparisons. The 3D route rejects 2D samples; select the separate 2D task for those samples.

Shared extraction uses deterministic rules and no semantic or LLM judge.
