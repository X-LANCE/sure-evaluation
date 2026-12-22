# OCRBench task route

The route evaluates the converted `test` split with the OCRBench v1 rule:
after Unicode/case/whitespace normalization, a sample is correct when any
reference answer is contained in the model response. Additional guarded
punctuation/whitespace and math-formatting fallbacks handle markdown,
thousands separators, non-operator punctuation spacing, and LaTeX whitespace
differences while preserving operators and math/code characters.
The report keeps source-dataset and question-type breakdowns as well as
per-sample decisions.

Discover and run it through the standard pipeline interface:

```bash
sure-eval metric routes ocrbench --language n/a --metric ocrbench_score --json
sure-eval metric describe ocrbench \
  --pipeline-id ocrbench.any.ocrbench_score.conversion_vision_ocrbench_test_v1.ocrbench_score_v2 \
  --output pipeline.json
sure-eval metric run --pipeline pipeline.json \
  --samples-jsonl converted/ocrbench_test/samples.jsonl \
  --predictions-jsonl predictions.jsonl --output-dir reports/ocrbench
```

See the [public task guide](../../../../../docs/tasks/ocrbench.md) for input roles,
exact routes, score units, environment requirements, and CLI examples.
