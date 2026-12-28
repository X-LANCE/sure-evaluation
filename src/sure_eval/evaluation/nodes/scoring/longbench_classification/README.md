# LongBench classification credit

## Purpose

Compute the LongBench TREC/LSHT classification protocol independently of
SURE's existing exact-label accuracy scorer.

## Task scenarios

Profiles `trec` and `lsht` use `scoring/longbench_classification` (`v1`). Each
profile belongs to a distinct exact pipeline identity.

## Input

The task pipeline supplies a reference object with nonempty string lists
`answers` and `all_classes`, plus a raw prediction string. Labels in
`all_classes` must be unique, and each reference answer must belong to that
inventory. The files use `ref`/`hyp` roles aligned by `instance_id`.

Preserve `all_classes` ordering as provided by the benchmark. Both profiles use
`prediction.lstrip('\n').split('\n')[0]`, without lowercasing, stripping label
prefixes or removing reasoning tags.

## Output

The per-example `score` is the maximum classification credit over references,
on a 0–1 scale. Diagnostics include `profile`, `processed_prediction`,
`reference_scores` and the upstream revision. The task averages example
scores; multiply the mean by 100 and round to two decimals for the LongBench
display scale.

## Versioned computation

Match case-sensitive class-name substrings in the prediction. Apply upstream's
ordered, in-place removal of nonidentical matches contained in the reference.
If the reference remains among the matches, award `1 / number_of_matches`;
otherwise award zero. The in-place removal behavior is retained intentionally
for parity, including its order dependence on nested class names.

## Runtime and assets

Pure Python, in process. No optional package, model, checkpoint, or network
connection is needed at scoring time.

## Sources and references

Adapted from [LongBench metrics.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)
and [eval.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py).
See `source_lock.json` and `LICENSE.longbench` for provenance and the retained
MIT copyright/license notice.

## Limitations

This measures substring-based fractional credit, not exact-label accuracy.
Incorrect or differently ordered class inventories change the protocol.
Benchmark comparability also depends on equivalent prompts and generation.
