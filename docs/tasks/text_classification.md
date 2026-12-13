# Text classification

The default route remains SURE's local label-accuracy protocol. The LongBench
TREC and LSHT profiles use separate pipeline IDs and their upstream matching
rules.

| Protocol | Exact pipeline ID |
| --- | --- |
| SURE label accuracy (default) | `text_classification.any.accuracy.text_classification_v1` |
| LongBench TREC | `text_classification.any.accuracy.longbench_classification_trec_v1` |
| LongBench LSHT | `text_classification.any.accuracy.longbench_classification_lsht_v1` |

All routes use metric `accuracy` and read `ref`/`hyp` JSONL aligned by unique
`instance_id`. Select an exact pipeline ID because metric-only discovery keeps
the existing default.

The SURE route requires a nonempty reference `label` string. It compares the
final nonempty prediction line after case folding and removal of common label
prefixes and wrappers. This is a local exact-label score, not the LongBench
classification protocol.

Both LongBench profiles require a nonempty `answers` list and a nonempty
`all_classes` list of unique nonempty strings; reference answers must belong
to that class list. They select the first response line after removing leading
newline characters, then apply case-sensitive class-substring matching and
the upstream rule for removing matches contained in the reference class. If
the reference class is among the remaining matches, its score is the reciprocal
of the match count; otherwise it is zero. Multiple reference answers take the
maximum score.

These rules follow LongBench revision
`2e00731f8d0bff23dc4325161044d0ed8af94c1e`:
[classification metric](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)
and [response preprocessing](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py).

Primary scores are means on a 0–1 scale; higher is better. LongBench reports
also expose `details.official_score` on the upstream rounded 0–100 scale. See
the [shared contract and CLI example](../contracts/text_predictions.md) for
raw-response requirements and provenance.
