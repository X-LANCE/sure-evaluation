# MMMU

This task scores externally generated answers for the **validation, all 30 subjects** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `accuracy` | `mmmu.any.accuracy.conversion_vision_mmmu_validation_v1.mmmu_accuracy_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/mmmu_accuracy`](../../src/sure_eval/evaluation/nodes/scoring/mmmu_accuracy/README.md). Scores are fractions in **[0, 1]**;
higher is better.

Accuracy is correct samples divided by all samples. Reports include domain, subject, and question-type accuracy.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Samples retain ordered images and metadata.subject. Multiple-choice samples need choices; open-ended samples use the converted free_form type. metadata.question_type supplies question-type breakdowns.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_mmmu_validation/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes mmmu --language any --metric accuracy --json
sure-eval metric describe mmmu \
  --pipeline-id mmmu.any.accuracy.conversion_vision_mmmu_validation_v1.mmmu_accuracy_v2 \
  --output /tmp/mmmu-pipeline.json
sure-eval env setup --pipeline /tmp/mmmu-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/mmmu-pipeline.json
sure-eval metric run --pipeline /tmp/mmmu-pipeline.json \
  --samples-jsonl converted/mmmu/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/mmmu --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

Multiple-choice answer extraction uses local rules. Open-ended responses use the MMMU official `parse_open_response` / `eval_open` parser (numeric candidates rounded to two decimals, lowercase substring matching against references, and list-valued reference answers supported); it does not implement semantic judging beyond the official rule.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/mmmu/README.md).
