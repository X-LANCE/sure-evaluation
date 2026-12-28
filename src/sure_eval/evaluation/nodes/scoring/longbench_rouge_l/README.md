# LongBench English ROUGE-L

## Purpose

Compute the LongBench English summarization ROUGE-L protocol using a fixed
ROUGE implementation, independently of SURE's custom token-level LCS scorer.

## Task scenarios

Profiles `multi_news`, `gov_report` and `samsum` use the versioned
`scoring/longbench_rouge_l` (`v1`) node. Profiles are included in exact pipeline
identities.

## Input

The task supplies a nonempty `answers` list of nonempty reference strings and
the raw prediction string, from `ref` and `hyp` files aligned by `instance_id`.
SAMSum uses `prediction.lstrip('\n').split('\n')[0]`; Multi-News and GovReport
retain the full response. The node does not lowercase, retokenize, strip
prefixes, or remove reasoning tags before calling ROUGE.

## Output

The per-example `score` is the maximum ROUGE-L F measure over references on a
0–1 scale. Diagnostics include the profile, processed prediction, per-reference
scores, upstream revision and ROUGE version. Average examples, multiply by 100
and round to two decimals for the official LongBench display scale.

## Versioned computation

Call `rouge.Rouge().get_scores([prediction], [reference], avg=True)['rouge-l']['f']`
using `rouge==1.0.1`. As in LongBench, scorer exceptions return zero, including
empty response failures. Missing or incompatible dependencies fail explicitly
before scoring and never become zero scores.

## Runtime and assets

Install `sure-evaluation[longbench]` into the scoring interpreter. The optional
extra pins `rouge==1.0.1`; this is the `rouge` package, not `rouge-score`.
The node validates that version at runtime. Node discovery imports no optional
dependency. No model, checkpoint or scoring-time network access is required.
The `pip` runtime declaration lets environment checks detect a missing import
and offers installation of the pinned dependency into the scoring interpreter.

## Sources and references

Adapted from [LongBench metrics.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)
and [eval.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py).
LongBench lists `rouge` without a version; this node fixes version 1.0.1 to
make its own computation reproducible. See `source_lock.json` and the retained
MIT notice in `LICENSE.longbench`.

## Limitations

This covers English summarization. It does not implement the Chinese
jieba-based ROUGE path. Scores are not interchangeable with SURE's custom
`text_summarization_v1` tokenization. Equivalent benchmark prompts and model
generation settings are still necessary for cross-run comparisons.
