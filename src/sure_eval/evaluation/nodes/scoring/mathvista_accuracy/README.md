# MathVista Scoring

## Purpose

Score aligned visual benchmark samples and model responses using this local
implementation. Accuracy is correct samples divided by all samples. Integer answers use integer normalization; floating answers allow half a unit at metadata.precision. Reports include answer/question type and source, category, task, context, grade, language, and skill breakdowns.

## Task Scenarios

- `mathvista/any/accuracy`: `mathvista.any.accuracy.conversion_vision_mathvista_testmini_v1.mathvista_accuracy_v2` (default).

Task guides: [mathvista](../../../../../../docs/tasks/mathvista.md).

## Input

Schema: `vision_samples_and_predictions`. File-facing task routes accept
`samples_jsonl` and `predictions_jsonl`; this node consumes parsed rows aligned
by unique `sample_id`. Missing, extra, or duplicate prediction IDs are rejected.
See the [shared contract](../../../../../../docs/contracts/vision_question_answering.md).

Preserve metadata.answer_type and metadata.precision. Multiple-choice answers use text with matching choice indices; integer/float answers use task_type=numeric, and list answers use free_form.

## Output

Schema: `mathvista_accuracy_report`. The node returns a `PipelineNodeResult`
with `accuracy`, `breakdowns`, `per_sample`. The task executor selects the primary score for `report.json`.
Scores are fractions in [0, 1], higher is better; fields ending in `_100`
are scaled to [0, 100].

## Versioned Computation

Node ID: `scoring/mathvista_accuracy`. Version: `v2`.

Internal stages: `prediction_alignment` → `answer_type_normalization` → `vision_answer_extraction` → `accuracy` → `metadata_breakdowns`.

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

The original query is retained for model adapters. Extraction uses local rules, without an LLM. Equivalent duplicate option texts are supported. List answers use normalized text matching rather than structural list comparison.

Shared extraction uses deterministic rules and no semantic or LLM judge.
