# CV-Bench 3D

This task scores externally generated answers for the **3D** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `accuracy` | `cvbench_3d.any.accuracy.conversion_vision_cvbench_3d_v1.cvbench_accuracy_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/cvbench_accuracy`](../../src/sure_eval/evaluation/nodes/scoring/cvbench_accuracy/README.md). Scores are fractions in **[0, 1]**;
higher is better.

The primary score is source macro accuracy. With the converted 3D profile there is one source, Omni3D, so this equals its accuracy. Reports retain overall accuracy and Depth/Distance task scores.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Samples use dataset=CV-Bench-3D, task_type=multiple_choice, and metadata.dimension=3D. metadata.source and metadata.task are required.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_cvbench_3d/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes cvbench_3d --language any --metric accuracy --json
sure-eval metric describe cvbench_3d \
  --pipeline-id cvbench_3d.any.accuracy.conversion_vision_cvbench_3d_v1.cvbench_accuracy_v2 \
  --output /tmp/cvbench_3d-pipeline.json
sure-eval env setup --pipeline /tmp/cvbench_3d-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/cvbench_3d-pipeline.json
sure-eval metric run --pipeline /tmp/cvbench_3d-pipeline.json \
  --samples-jsonl converted/cvbench_3d/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/cvbench_3d --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

Use the converted Omni3D profile for benchmark comparisons. This route rejects 2D samples; 2D has its own task and route.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/cvbench_3d/README.md).
