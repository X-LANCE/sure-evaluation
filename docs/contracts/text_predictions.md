# Text benchmark inputs and reports

Each UTF-8 JSONL file contains one object per physical line, keyed by a unique
nonempty string `instance_id`. Reference and prediction files must contain
the same nonempty set of IDs. Scoring follows reference order. See the
[task guides](../tasks/README.md#text-benchmarks) for reference fields.

A successful prediction supplies `status: "ok"` and a string `prediction.text`.
An inference failure uses `status: "error"` and receives zero credit; failed
items remain in the aggregate denominator. Each report records the exact
pipeline and ordered nodes, the aggregate score and per-item decisions.

## Choose the scoring protocol explicitly

The original seven SURE routes retain their existing input fields and scoring
rules. For their `protocol: "reasoning_v1"` predictions, scoring uses text
following the last closing `</think>` marker. A missing marker yields an empty
answer. These local answer-extraction and scoring rules must not be described
as automatically equivalent to a named benchmark's official evaluation.

The seven additional LongBench profiles use separate exact pipeline IDs:

| Task | LongBench profiles | Reference fields |
| --- | --- | --- |
| `text_qa` | `multifieldqa_en`, `triviaqa` | Nonempty `answers` list of nonempty strings |
| `text_classification` | `trec`, `lsht` | Nonempty `answers` list and nonempty `all_classes` list of unique nonempty strings; all answers must belong to the class list |
| `text_summarization` | `multi_news`, `gov_report`, `samsum` | Nonempty `answers` list of nonempty strings |

For these profiles, omit `protocol` or set `protocol: "raw_v1"`. The scorer
preserves the raw `prediction.text`, including leading whitespace and any
literal reasoning markers, then applies only the selected benchmark profile's
preprocessing. `reasoning_v1` and unknown protocol values are rejected rather
than silently altering the benchmark response. A nonempty reference is still
required for an error prediction.

Example LongBench QA inputs:

```json
{"instance_id":"qa-1","answers":["the cat","cat"]}
```

```json
{"instance_id":"qa-1","status":"ok","protocol":"raw_v1","prediction":{"text":"cat"}}
```

Select `text_qa.any.f1.longbench_qa_triviaqa_v1` for TriviaQA or
`text_qa.any.f1.longbench_qa_multifieldqa_en_v1` for MultiFieldQA-en. The
prediction adapter must not silently mix examples from different benchmark
profiles in a run; the exact selected pipeline determines the profile.

LongBench reports identify `details.benchmark`, `details.profile`,
`details.source_revision`, and `details.score_scale`. The primary score is a
mean on the 0–1 scale. `details.official_score` is that mean multiplied by 100
and rounded to two decimal places, matching the official aggregate display.
Per-item results remain unrounded.

The protocol source is LongBench revision
`2e00731f8d0bff23dc4325161044d0ed8af94c1e`; see the
[task guides](../tasks/README.md#text-benchmarks) for metric definitions and
runtime requirements. Matching scoring logic assumes the same examples,
reference answers and raw model responses as the official evaluation.

Results previously produced by the local SURE routes keep their original
meaning. Do not relabel those scores as official LongBench results. Re-score
saved raw predictions with the correct references, class inventory where
needed, and a LongBench pipeline; no new model inference is required if those
inputs were retained.

## Score one local SURE example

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
