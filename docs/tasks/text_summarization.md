# Text summarization

- `text_summarization.any.rouge_l.text_summarization_v1` scores LongBench Multi-News, GovReport and SAMSum using `rouge_l`. A reference `summary` string. Compute the longest common subsequence over case-folded ASCII alphanumeric runs and individual CJK characters (U+4E00–U+9FFF). Combine precision and recall using their harmonic mean.

The primary score is a mean over aligned items on a 0–1 scale. Higher is better. See the [shared contract and CLI example](../contracts/text_predictions.md).
