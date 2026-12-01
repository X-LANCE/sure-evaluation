# Short-answer QA

- `text_qa.any.exact_match.text_qa_v1` scores LongBench MultiFieldQA-en and TriviaQA using `exact_match`. A list of `answers` or one `answer` string. Case-fold the final nonempty line, collapse whitespace and strip punctuation. Award credit for matching any normalized reference. At least one reference must retain text after normalization.

The primary score is a mean over aligned items on a 0–1 scale. Higher is better. See the [shared contract and CLI example](../contracts/text_predictions.md).
