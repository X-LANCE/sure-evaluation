# ChartQA

This task scores externally generated answers for the **test** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `relaxed_accuracy` | `chartqa.any.relaxed_accuracy.conversion_vision_chartqa_test_v2.chartqa_relaxed_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/chartqa_relaxed`](../../src/sure_eval/evaluation/nodes/scoring/chartqa_relaxed/README.md). Scores are fractions in **[0, 1]**;
higher is better.

Relaxed accuracy is correct samples divided by all samples. Numeric answers allow an absolute difference of at most 5% of the reference magnitude; a zero reference requires an exact numeric match. Yes/No answers use the shared yes/no extractor, and text answers extract the final answer segment before normalized exact matching. Reports include numeric/text/yes-no and human/augmented source scores.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Preserve metadata.answer_kind (numeric, yes_no, or text) and metadata.chartqa_type. Numeric samples use task_type=numeric; Yes/No samples use task_type=yes_no; text samples use task_type=free_form. Older converted samples that still mark Yes/No as free_form are normalized to yes_no during scoring.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_chartqa_test/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes chartqa --language any --metric relaxed_accuracy --json
sure-eval metric describe chartqa \
  --pipeline-id chartqa.any.relaxed_accuracy.conversion_vision_chartqa_test_v2.chartqa_relaxed_v2 \
  --output /tmp/chartqa-pipeline.json
sure-eval env setup --pipeline /tmp/chartqa-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/chartqa-pipeline.json
sure-eval metric run --pipeline /tmp/chartqa-pipeline.json \
  --samples-jsonl converted/chartqa/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --output-dir reports/chartqa --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

Numeric extraction prefers boxed values, explicit answer markers, and answer statements on the first or last response line, falling back to the last numeric token; request a concise final answer to reduce ambiguity. Yes/No answers use explicit markers, leading/standalone lines, conclusion phrasing, and finally a unique yes/no token fallback. Text answers extract a final answer segment (boxed, answer marker, final bold/last line) and then use local Unicode, case, whitespace, and edge-punctuation normalization. This is not semantic answer judging.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/chartqa/README.md).
