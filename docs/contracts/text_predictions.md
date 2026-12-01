# Text benchmark inputs and reports

Each UTF-8 JSONL file contains one object per physical line, keyed by a unique
nonempty string `instance_id`. Reference and prediction files must contain
the same nonempty set of IDs. Scoring follows reference order. See the
[task guides](../tasks/README.md#text-benchmarks) for reference fields.

A successful prediction supplies `status: "ok"` and `prediction.text`. An
inference failure uses `status: "error"` and receives zero credit. For
`protocol: "reasoning_v1"`, scoring uses text following the last closing
`</think>` marker. A missing marker yields an empty answer. Each report
records the exact pipeline and ordered nodes, the aggregate score and
per-item decisions.

## Score one example

```sh
printf '%s\n' '{"instance_id":"sum-1","summary":"one two"}' > refs.jsonl
printf '%s\n' '{"instance_id":"sum-1","status":"ok","prediction":{"text":"one three"}}' > predictions.jsonl
sure-eval metric routes text_summarization --metric rouge_l --json
sure-eval metric describe text_summarization --pipeline-id text_summarization.any.rouge_l.text_summarization_v1 --output pipeline.json
sure-eval env setup --pipeline pipeline.json --dry-run --json
sure-eval env check --pipeline pipeline.json --json
sure-eval metric run --pipeline pipeline.json --ref-file refs.jsonl --hyp-file predictions.jsonl --output-dir results --validate-env --json
```

The two sequences share one of two tokens. The ROUGE-L F1 score is 0.5.
Read `results/report.json` for the decision and `results/pipeline_description.json`
for its route and node identity.
