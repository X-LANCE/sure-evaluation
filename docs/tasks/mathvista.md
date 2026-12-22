# MathVista

This task scores externally generated answers for the **testmini** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `accuracy` | `mathvista.any.accuracy.conversion_vision_mathvista_testmini_v1.mathvista_accuracy_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/mathvista_accuracy`](../../src/sure_eval/evaluation/nodes/scoring/mathvista_accuracy/README.md). Scores are fractions in **[0, 1]**;
higher is better.

Accuracy is correct samples divided by all samples. Integer answers use integer normalization; floating answers allow half a unit at metadata.precision. Reports include answer/question type and source, category, task, context, grade, language, and skill breakdowns.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Preserve metadata.answer_type and metadata.precision. Multiple-choice answers use text with matching choice indices; integer/float answers use task_type=numeric, and list answers use free_form.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_mathvista_testmini/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes mathvista --language any --metric accuracy --json
sure-eval metric describe mathvista \
  --pipeline-id mathvista.any.accuracy.conversion_vision_mathvista_testmini_v1.mathvista_accuracy_v2 \
  --output /tmp/mathvista-pipeline.json
sure-eval env setup --pipeline /tmp/mathvista-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/mathvista-pipeline.json
sure-eval metric run --pipeline /tmp/mathvista-pipeline.json \
  --samples-jsonl converted/mathvista/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/mathvista --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

The original query is retained for model adapters. Extraction uses local rules, without an LLM. Equivalent duplicate option texts are supported. List answers use normalized text matching rather than structural list comparison.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/mathvista/README.md).
