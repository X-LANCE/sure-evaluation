# MMBench

This task scores externally generated answers for the **English dev** profile.
The scoring language selector is `any` (language-independent).

## Metrics And Routes

| Metric | Exact pipeline ID |
| --- | --- |
| `circular_accuracy` | `mmbench.any.circular_accuracy.conversion_vision_mmbench_en_dev_v2.mmbench_circular_v2` |

All routes above are defaults for their respective metrics and use
[`scoring/mmbench_circular`](../../src/sure_eval/evaluation/nodes/scoring/mmbench_circular/README.md). Scores are fractions in **[0, 1]**;
higher is better.

Circular accuracy is the fraction of complete groups whose rounds are all correct. Round accuracy over all samples and category breakdowns are also reported. Incomplete groups are excluded from the main denominator and listed in diagnostics.

## Input Contract

Required roles are `samples_jsonl` and `predictions_jsonl`, plus `groups_jsonl`.
Use the shared [Vision Question Answering Contract](../contracts/vision_question_answering.md):
UTF-8 JSONL, one row per sample/response, aligned by unique `sample_id`.
Prediction IDs must match sample IDs exactly. Image paths must exist and are
resolved relative to the sample manifest when not absolute.

Samples use task_type=multiple_choice. Also provide groups_jsonl: each group has group_id, sample_ids, complete, round_count, and expected_round_count. Keep the converter-generated groups.jsonl with its matching samples.jsonl.

The [dataset converter](../../src/sure_eval/evaluation/conversion/vision_mmbench_en_dev/README.md)
materializes the source Parquet profile into this contract. Conversion needs
PyArrow (install the `datasets` extra); scoring runs in the base package.
Keep converted images, manifests, predictions, and reports outside git.

## CLI Usage

Run these commands from the repository root, with the converted samples and
model predictions already available:

```bash
sure-eval metric routes mmbench --language any --metric circular_accuracy --json
sure-eval metric describe mmbench \
  --pipeline-id mmbench.any.circular_accuracy.conversion_vision_mmbench_en_dev_v2.mmbench_circular_v2 \
  --output /tmp/mmbench-pipeline.json
sure-eval env setup --pipeline /tmp/mmbench-pipeline.json --dry-run
sure-eval env check --pipeline /tmp/mmbench-pipeline.json
sure-eval metric run --pipeline /tmp/mmbench-pipeline.json \
  --samples-jsonl converted/mmbench/samples.jsonl \
  --predictions-jsonl predictions.jsonl \
  --groups-jsonl converted/mmbench/groups.jsonl \
  --output-dir reports/mmbench --validate-env --json
```

## Output And Limits

`report.json` contains the selected metric, primary score, per-sample results,
and the breakdowns described above. `pipeline_description.json` preserves the
exact pipeline identity, input roles, and scoring node.

The converter preserves published rounds, recognizes the three-round fixed meta-option pattern, and marks unresolved incomplete groups. No missing rounds are synthesized. Answer extraction uses local rules, without an LLM judge.

Multiple-choice responses that identify different candidate answers are
ambiguous and count as incorrect; listing every option cannot earn credit.
Equivalent duplicate option text remains supported. For free-form and numeric
protocols, follow the task-specific matching rules above.

The scorer runs in process without model weights or optional node environments.
It evaluates model outputs; model inference and dataset acquisition belong to
the caller. See the [task-local guide](../../src/sure_eval/evaluation/tasks/mmbench/README.md).
