# MME

This task scores externally generated answers for the **test** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `acc` | `mme.any.acc.conversion_vision_mme_test_v1.mme_accuracy_v2` |
| `acc_plus` | `mme.any.acc_plus.conversion_vision_mme_test_v1.mme_accuracy_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/mme_accuracy`](../../src/sure_eval/evaluation/nodes/scoring/mme_accuracy/README.md). Scores are fractions in **[0, 1]**;
higher is better.

ACC is the fraction of correct questions. ACC+ is the fraction of pairs for which both questions are correct. Both metrics are reported on every run; the selected metric determines report.score.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Samples use task_type=yes_no and metadata.category, metadata.pair_id, and metadata.pair_position (0 or 1). Every pair must contain exactly two samples with positions 0 and 1.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_mme_test/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes mme --language any --metric acc --json
sure-eval metric describe mme \
  --pipeline-id mme.any.acc.conversion_vision_mme_test_v1.mme_accuracy_v2 \
  --output /tmp/mme-pipeline.json
sure-eval env setup --pipeline /tmp/mme-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/mme-pipeline.json
sure-eval metric run --pipeline /tmp/mme-pipeline.json \
  --samples-jsonl converted/mme/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/mme --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

Responses containing both Yes and No are invalid. Scores are fractions, not the category-summed MME leaderboard point total.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/mme/README.md).
