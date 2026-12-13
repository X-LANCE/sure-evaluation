# accuracy

## Purpose

Score class labels using SURE's local exact-label accuracy protocol.

## Task Scenarios

Selected by `text_classification.any.accuracy.text_classification_v1`.

## Input

UTF-8 JSONL references and hypotheses aligned by unique `instance_id`. A nonempty `label` string.

## Output

Normalized labels and per-item correctness. Higher scores are better.

## Versioned Computation

`scoring/text_classification` v1. Compare the final nonempty line with the gold label after case folding and removal of common label prefixes and wrappers.

## Runtime and Assets

Runs in the scoring interpreter using the Python standard library.

## Source and References

[Task guide](../../../../../../docs/tasks/text_classification.md) and [node implementation](node.py).

## Limitations

Explanations following the final label may change the extracted value.
This node does not implement LongBench's class-substring matching and partial
credit rules. Use a `scoring/longbench_classification` profile for TREC or LSHT
compatibility; this node's existing behavior and pipeline ID are retained.
