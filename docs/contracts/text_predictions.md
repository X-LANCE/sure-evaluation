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

## Per-item verifier

All seven text metric routes emit supplementary diagnostics through the same
scoring command. Read `details.items[i].verifier` for the decision on one
answer and `details.verifier` for the aggregate schema `sure.text_verifier.v1`.
The current diagnostic revision is `1.1`.
The original metric supplies the primary score, parsed answer and gold fields.

| Metric | What can be checked on one answer |
| --- | --- |
| Multiple choice | Strict final-line format, extraction with accepted formatting and correctness of the extracted choice. A final line explicitly listing alternatives or naming a single out-of-set choice has its own outcome. Other unmatched text is unparsed. |
| Numeric exact match | Final number extraction and correctness. Explicit arithmetic equalities are checked using exact rational arithmetic with operator precedence, parentheses, signed decimals, thousands separators and chained equals. The checker accepts complete equations on a line, GSM8K double angle brackets, and selected delimited LaTeX expressions. A leading Markdown dash followed by whitespace is ambiguous and skipped for an undelimited line. Step evidence includes the expression and result. Unsupported notation and missing steps leave full derivation validity unassessed. |
| IFEval | Each official instruction ID and its parameters, strict and loose results, plus counts grouped by instruction. Reports use independent Python random streams (seed 0, reference order). Single-character frequency requests include a literal occurrence count. The pinned official checker can substitute a random letter for punctuation. |
| Paragraph retrieval | Number mentions, matches to the best reference paragraph, and whether the output names only that target, mixes numbers, misses the target or contains no number. Counts include repeated mentions as in the metric. |
| Classification | Correct label, incorrect in-set label, out-of-set label, or mismatch with an unknown inventory. A reference may supply a per-example `all_classes` list and a `subject` to group gold-to-predicted confusions. |
| Short QA | Normalized answer presence, match to any reference alias and the original aliases that matched. Semantic equivalence beyond these aliases is unassessed. |
| Summarization | ROUGE-L token overlap, precision and recall. Optional reference field `source_text` enables checking whether the same written numerals occur in the target source. Evidence includes first character offsets in the delivered answer and source. A second check lists reference numerals missing from the answer. Source-grounded factual support and key-fact coverage are explicitly unassessed. |

Every item also records whether an answer was available. Inference errors,
missing reasoning end markers and empty final answers have distinct outcomes.
The verifier keeps the final line and available runtime metadata. A recorded
token count equal to the requested positive output budget gives
`at_output_budget: true`. Missing measurement gives `null`.

For each check, the aggregate supplies pass, fail, unknown, assessed, coverage
(assessed divided by total), and pass rate. The rate divides passes by assessed items and is null for an empty
denominator. For instance, a correct choice rendered as `**B**` passes the
choice-correctness check and fails strict format. An unparsed choice contributes
to the unknown count for choice correctness. The metric score itself still
uses the full set of references as its denominator.

Numeral checks use ASCII digit runs with internal comma or decimal separators.
For example, “150” does not match “1500”. Signs, units and word numerals
are outside this check. Numeric spelling is compared literally. A missing
source or an answer with no numerals gives an unknown source-match check.
An empty reference numeral set gives an unknown reference-repetition check.
Each counted numerator uses distinct spellings. Numeral matches can occur
in unrelated claims, and valid paraphrases can change or omit numerals.

Arithmetic evidence checks exact written equalities up to 256 characters.
Approximations, unsupported notation, symbolic variables and units are outside
this grammar. A false equality can also reflect rounding to a displayed decimal.
Each task retains its published primary metric. The diagnostic version and
coverage accompany supplementary results.
