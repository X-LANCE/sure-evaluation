# DocVQA task route

The route evaluates `DocVQA/validation` with multi-reference ANLS. It computes
the normalized Levenshtein score against every reference, keeps the maximum,
and sets scores below `0.5` to zero. The report also contains exact accuracy,
question-type breakdowns, and per-sample scores.

Discover and run it through the standard pipeline interface:

```bash
sure-eval metric routes docvqa --language n/a --metric anls --json
sure-eval metric describe docvqa \
  --pipeline-id docvqa.any.anls.conversion_vision_docvqa_validation_v1.docvqa_anls_v2 \
  --output pipeline.json
sure-eval metric run --pipeline pipeline.json \
  --samples-jsonl converted/docvqa_validation/samples.jsonl \
  --predictions-jsonl predictions.jsonl --output-dir reports/docvqa
```

See the [public task guide](../../../../../docs/tasks/docvqa.md) for input roles,
exact routes, score units, environment requirements, and CLI examples.
