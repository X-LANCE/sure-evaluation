# LongBench English QA F1

## Purpose

Compute the LongBench English QA token-overlap F1 protocol, independently of
the existing SURE normalized exact-match scorer.

## Task scenarios

Profiles `multifieldqa_en` and `triviaqa` use the versioned
`scoring/longbench_qa` node. Their profile names are part of the exact pipeline
identity; the dataset cannot change silently within a selected route.

## Input

The task pipeline supplies a reference object with a nonempty `answers` list of
nonempty strings and the raw prediction string. Files use the shared `ref` and
`hyp` roles and align by `instance_id`. Schema errors fail rather than score.

TriviaQA uses `prediction.lstrip('\n').split('\n')[0]`. MultiFieldQA-en retains
the full prediction. The node does not remove reasoning tags, answer prefixes,
or leading spaces. Those would change the benchmark protocol.

## Output

The per-example `score` is the maximum F1 over references, on a 0–1 scale.
Diagnostics include `profile`, `processed_prediction`, `reference_scores` and
the upstream revision. Task aggregation averages example scores; the LongBench
display score is that mean multiplied by 100 and rounded to two decimals.

## Versioned computation

Node `scoring/longbench_qa`, version `v1`. Lowercase, remove ASCII punctuation,
remove English articles `a`, `an`, `the`, and collapse whitespace. Compute token
overlap using token multiplicities, then precision, recall and harmonic mean.
No overlap, including two normalized empty answers, scores zero.

## Runtime and assets

Runs in process using the Python standard library. No external package, model,
checkpoint, or network connection is needed.

## Sources and references

Adapted from [LongBench metrics.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)
and [eval.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py).
`source_lock.json` records the immutable revision. The upstream MIT license and
copyright notice are preserved in `LICENSE.longbench`.

## Limitations

This node covers English QA, not LongBench's jieba-based Chinese QA protocol.
It is not the existing `text_qa_v1` exact-match metric. Benchmark comparability
also requires equivalent input data, prompts and model-generation settings.
