# Text generation

The numeric exact-match route consumes two UTF-8 JSONL files aligned by unique
`instance_id`. References carry an `answer` string. Hypotheses use the SURE
prediction contract with `status` and `prediction.text`. The final nonempty
line must contain a signed or unsigned decimal number, optionally preceded by
`####`. Comma-separated thousands and trailing zeroes normalize exactly.
An unparseable answer or inference error scores zero. Missing or duplicate IDs
invalidate the run. Scores range from zero to one.

The `multiple_choice_accuracy` route reads an allowed-letter string in
`choices` and a gold letter in `answer`. A single allowed uppercase letter
on the final line is required. The supplementary `formatted_accuracy`
statistic also accepts a single final option with common Markdown or LaTeX
wrappers or an explicit answer label. The details include both extracted
letters per item and the number parsed by the supplementary rule. Incomplete
reasoning and ambiguous final expressions receive no credit.

The `paragraph_retrieval` route reads
`answers` in LongBench's English passage retrieval format. It takes the
largest fraction of generated numbers matching any one gold paragraph.

The `ifeval_strict` route accepts the official key, prompt, instruction IDs
and keyword arguments. Its main score is prompt-level strict accuracy.
The details include prompt-level loose accuracy and instruction-level strict
and loose accuracy. Install the pinned Google evaluation module and its
dependencies, or use the verified data cache from the text benchmark.
For all four existing routes the SURE `reasoning_v1` protocol scores the text
following the last closing `</think>` marker. A missing marker gives an empty
answer. This adapter policy is separate from a benchmark's official response
preprocessing. The dedicated LongBench-compatible QA, classification and
summarization profiles require raw responses and do not use this adapter.

## Exact routes

- `text_generation.any.numeric_exact_match.numeric_exact_match_v1` scores GSM8K using `numeric_exact_match`. A decimal string in `answer`. Parse the final nonempty line, remove an optional `####` prefix and compare decimal values exactly. Thousands separators and trailing zeros are supported.
- `text_generation.any.multiple_choice_accuracy.multiple_choice_accuracy_v1` scores C-Eval and MMLU-Pro using `multiple_choice_accuracy`. An allowed-letter string in `choices` and one gold letter in `answer`. Compare a single uppercase final-line letter with the gold option. Also compute formatted accuracy after stripping supported answer prefixes and Markdown or LaTeX wrappers. Both accuracies use all questions as their denominator.
- `text_generation.any.ifeval_strict.ifeval_strict_v1` scores IFEval using `ifeval_strict`. The official fields `key`, `prompt`, `instruction_id_list` and `kwargs`. Apply the pinned Google strict and loose instruction checks. The primary score is the fraction of prompts satisfying every constraint under the strict check.
- `text_generation.any.paragraph_retrieval.paragraph_retrieval_v1` scores LongBench passage_retrieval_en using `paragraph_retrieval`. One or more `answers` of the form `Paragraph N`. Extract digit sequences from the response. For each gold paragraph, divide the number of matches by the total number of extracted numbers and take the maximum.

[Shared input contract and CLI example](../contracts/text_predictions.md)

The numeric and multiple-choice routes above retain their documented SURE
answer-extraction rules. Running data from a named dataset through a local
protocol does not by itself establish parity with that dataset's leaderboard.
The separate LongBench profiles are listed in the [QA](text_qa.md),
[classification](text_classification.md), and [summarization](text_summarization.md)
guides. Existing numeric, choice, IFEval and retrieval pipeline IDs are unchanged.

## IFEval runtime

Use the Google Research evaluator at revision `87e25a5ba04d2c4cf0108f0cec96d648fe2b945a`. Add its checkout root to `PYTHONPATH` so the scoring interpreter can import `instruction_following_eval.evaluation_lib`. Install `absl-py`, `immutabledict`, `langdetect` and `nltk` in that interpreter. For sentence-tokenizer checks with recent NLTK, install its `punkt_tab` data and set `NLTK_DATA` if it lives outside the default search path. [Upstream evaluator](https://github.com/google-research/google-research/tree/87e25a5ba04d2c4cf0108f0cec96d648fe2b945a/instruction_following_eval)
