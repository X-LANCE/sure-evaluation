# OCRBench

This task scores externally generated answers for the **test** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `ocrbench_score` | `ocrbench.any.ocrbench_score.conversion_vision_ocrbench_test_v1.ocrbench_score_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/ocrbench_score`](../../src/sure_eval/evaluation/nodes/scoring/ocrbench_score/README.md). Scores are fractions in **[0, 1]**;
higher is better.

The score is the fraction of samples for which any normalized reference occurs in the response. The primary normalization applies Unicode NFKC, case folding, and whitespace collapsing; two guarded fallbacks tolerate punctuation/whitespace differences (thousands separators, markdown, non-operator punctuation) and math/LaTeX spacing differences for references with at least three alphanumeric characters. Operators and math/code characters, decimal points, digit-group separators, and numeric colons are preserved. score_100 is also reported, with source-dataset and question-type breakdowns.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Samples use task_type=free_form and metadata.reference_answers; answer is the fallback reference. metadata.source_dataset and metadata.question_type supply breakdowns.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_ocrbench_test/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes ocrbench --language any --metric ocrbench_score --json
sure-eval metric describe ocrbench \
  --pipeline-id ocrbench.any.ocrbench_score.conversion_vision_ocrbench_test_v1.ocrbench_score_v2 \
  --output /tmp/ocrbench-pipeline.json
sure-eval env setup --pipeline /tmp/ocrbench-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/ocrbench-pipeline.json
sure-eval metric run --pipeline /tmp/ocrbench-pipeline.json \
  --samples-jsonl converted/ocrbench/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/ocrbench --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

This route implements the local OCRBench v1 substring protocol. The primary score is a fraction, not a raw benchmark point sum; it does not provide an OCRBench v2 scorer. Punctuation/whitespace and math-formatting fallbacks are deliberately guarded: short alphanumeric references are excluded, decimal points are not stripped, operators and math/code characters are preserved, and math normalization keeps operators and punctuation, so matching does not collapse into arbitrary partial matching.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/ocrbench/README.md).
