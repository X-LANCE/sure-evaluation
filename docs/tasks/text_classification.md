# Text classification

- `text_classification.any.accuracy.text_classification_v1` scores LongBench TREC and LSHT using `accuracy`. A nonempty `label` string. Compare the final nonempty line with the gold label after case folding and removal of common label prefixes and wrappers.

The primary score is a mean over aligned items on a 0–1 scale. Higher is better. See the [shared contract and CLI example](../contracts/text_predictions.md).
