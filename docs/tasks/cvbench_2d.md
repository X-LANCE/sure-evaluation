# CV-Bench 2D

This task scores externally generated answers for the **2D** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `accuracy` | `cvbench_2d.any.accuracy.conversion_vision_cvbench_2d_v1.cvbench_accuracy_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/cvbench_accuracy`](../../src/sure_eval/evaluation/nodes/scoring/cvbench_accuracy/README.md). Scores are fractions in **[0, 1]**;
higher is better.

The primary score is the unweighted mean of per-source accuracy for ADE20K and COCO, rather than sample-weighted overall accuracy. Reports retain overall accuracy and Count/Relation task scores.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Samples use dataset=CV-Bench-2D, task_type=multiple_choice, and metadata.dimension=2D. metadata.source and metadata.task are required.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_cvbench_2d/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes cvbench_2d --language any --metric accuracy --json
sure-eval metric describe cvbench_2d \
  --pipeline-id cvbench_2d.any.accuracy.conversion_vision_cvbench_2d_v1.cvbench_accuracy_v2 \
  --output /tmp/cvbench_2d-pipeline.json
sure-eval env setup --pipeline /tmp/cvbench_2d-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/cvbench_2d-pipeline.json
sure-eval metric run --pipeline /tmp/cvbench_2d-pipeline.json \
  --samples-jsonl converted/cvbench_2d/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/cvbench_2d --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

The source macro averages sources present in the input. Use the full converted 2D profile with both ADE20K and COCO for benchmark comparisons.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/cvbench_2d/README.md).
