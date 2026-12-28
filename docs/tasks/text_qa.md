# Short-answer QA

The default `exact_match` route is the existing SURE protocol. LongBench
compatibility is provided by separate `f1` profiles; changing a metric does not
change the meaning of the existing pipeline ID.

| Protocol | Metric | Exact pipeline ID |
| --- | --- | --- |
| SURE normalized exact match (default) | `exact_match` | `text_qa.any.exact_match.text_qa_v1` |
| LongBench MultiFieldQA-en | `f1` | `text_qa.any.f1.longbench_qa_multifieldqa_en_v1` |
| LongBench TriviaQA | `f1` | `text_qa.any.f1.longbench_qa_triviaqa_v1` |

All routes read `ref` and `hyp` JSONL files aligned by unique `instance_id`.
The SURE route accepts an `answers` list or one `answer` string. It compares the
final nonempty line after case folding, whitespace normalization and punctuation
removal, taking any matching alias. At least one alias must retain text after
normalization. This local exact-match score is not the official LongBench F1.

The LongBench profiles require a nonempty `answers` list of nonempty strings.
They reproduce the English token-overlap F1 in LongBench revision
`2e00731f8d0bff23dc4325161044d0ed8af94c1e`: lowercase, remove ASCII
punctuation and articles (`a`, `an`, `the`), normalize whitespace, and compare
token counts. Each item receives the maximum F1 over its reference answers.
TriviaQA first selects `response.lstrip("\n").split("\n")[0]`;
MultiFieldQA-en scores the full response.

Use an exact pipeline ID to choose the desired profile:

```bash
sure-eval metric describe text_qa \
  --pipeline-id text_qa.any.f1.longbench_qa_triviaqa_v1 --output pipeline.json
sure-eval metric run --pipeline pipeline.json \
  --ref-file refs.jsonl --hyp-file predictions.jsonl --output-dir results --json
```

Primary scores are means on a 0–1 scale; higher is better. LongBench reports
also expose `details.official_score` as the mean multiplied by 100 and rounded
to two decimal places. See the [shared contract](../contracts/text_predictions.md)
for raw-response requirements and report provenance, and the pinned upstream
[metric implementation](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)
and [dataset profiles](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py).
