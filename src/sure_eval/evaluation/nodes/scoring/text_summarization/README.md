# rouge_l

## Purpose

Score LongBench Multi-News, GovReport and SAMSum responses.

## Task Scenarios

Selected by `text_summarization.any.rouge_l.text_summarization_v1`.

## Input

UTF-8 JSONL references and hypotheses aligned by unique `instance_id`. A reference `summary` string.

## Output

Per-item F1, LCS length and reference and hypothesis token counts. Higher scores are better.

## Versioned Computation

`scoring/text_summarization` v1. Compute the longest common subsequence over case-folded ASCII alphanumeric runs and individual CJK characters (U+4E00–U+9FFF). Combine precision and recall using their harmonic mean.

## Runtime and Assets

Runs in the scoring interpreter using the Python standard library.

## Source and References

[Task guide](../../../../../../docs/tasks/text_summarization.md) and [node implementation](node.py).

## Limitations

The tokenizer is tailored to English and Chinese and applies no stemming.
