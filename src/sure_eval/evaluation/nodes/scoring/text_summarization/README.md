# rouge_l

## Purpose

Score summaries using SURE's local token-level ROUGE-L F1 protocol.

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
This is a local protocol, not the LongBench `rouge.Rouge` implementation. Use
a `scoring/longbench_rouge_l` profile for LongBench-compatible scoring. The
existing node and pipeline ID keep their original tokenization and scores.
