# exact_match

## Purpose

Score LongBench MultiFieldQA-en and TriviaQA responses.

## Task Scenarios

Selected by `text_qa.any.exact_match.text_qa_v1`.

## Input

UTF-8 JSONL references and hypotheses aligned by unique `instance_id`. A list of `answers` or one `answer` string.

## Output

Extracted answer, normalized aliases and per-item credit. Higher scores are better.

## Versioned Computation

`scoring/text_qa` v1. Case-fold the final nonempty line, collapse whitespace and strip punctuation. Award credit for matching any normalized reference. At least one reference must retain text after normalization.

## Runtime and Assets

Runs in the scoring interpreter using the Python standard library.

## Source and References

[Task guide](../../../../../../docs/tasks/text_qa.md) and [node implementation](node.py).

## Limitations

The score measures short-answer exact match. Paraphrases may receive zero credit.
