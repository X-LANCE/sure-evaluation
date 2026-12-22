# DocVQA

This task scores externally generated answers for the **DocVQA validation** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `anls` | `docvqa.any.anls.conversion_vision_docvqa_validation_v1.docvqa_anls_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/docvqa_anls`](../../src/sure_eval/evaluation/nodes/scoring/docvqa_anls/README.md). Scores are fractions in **[0, 1]**;
higher is better.

For each sample, compute 1 - Levenshtein distance / max(prediction length, reference length) for every normalized reference, set similarities below 0.5 to zero, and take the maximum. ANLS is the mean across samples; exact accuracy and question-type scores are also reported.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Samples use task_type=free_form and metadata.reference_answers; answer is the fallback reference. metadata.question_types is a list used for breakdowns.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_docvqa_validation/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes docvqa --language any --metric anls --json
sure-eval metric describe docvqa \
  --pipeline-id docvqa.any.anls.conversion_vision_docvqa_validation_v1.docvqa_anls_v2 \
  --output /tmp/docvqa-pipeline.json
sure-eval env setup --pipeline /tmp/docvqa-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/docvqa-pipeline.json
sure-eval metric run --pipeline /tmp/docvqa-pipeline.json \
  --samples-jsonl converted/docvqa/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/docvqa --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

Empty predictions score zero. The scorer compares the entire normalized response, so model adapters should request a concise answer. This profile covers DocVQA validation, not other document-QA datasets.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/docvqa/README.md).
