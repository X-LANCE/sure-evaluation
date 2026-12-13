# Text summarization

The default route remains SURE's local token-level ROUGE-L F1. Separate
LongBench profiles reproduce its reference implementation and dataset-specific
response preprocessing.

| Protocol | Exact pipeline ID |
| --- | --- |
| SURE token ROUGE-L (default) | `text_summarization.any.rouge_l.text_summarization_v1` |
| LongBench Multi-News | `text_summarization.any.rouge_l.longbench_rouge_l_multi_news_v1` |
| LongBench GovReport | `text_summarization.any.rouge_l.longbench_rouge_l_gov_report_v1` |
| LongBench SAMSum | `text_summarization.any.rouge_l.longbench_rouge_l_samsum_v1` |

All routes use metric `rouge_l` and consume `ref`/`hyp` JSONL aligned by unique
`instance_id`. Choose an exact pipeline ID to select a LongBench profile.

The SURE route requires a reference `summary` string. It computes the longest
common subsequence over case-folded ASCII alphanumeric runs and individual CJK
characters (U+4E00–U+9FFF), then takes the harmonic mean of precision and recall.
This tokenizer defines a local score and does not claim LongBench parity.

LongBench profiles require a nonempty `answers` list of nonempty reference
strings and the optional dependency:

```bash
pip install -e '.[longbench]'
```

The backend is pinned to `rouge==1.0.1`. The profiles call its ROUGE-L F score
without applying the SURE tokenizer or case folding, and take the maximum
across references. SAMSum selects the first line after removing leading
newline characters. Multi-News and GovReport keep the full response.
An empty response receives zero credit.

The dataset profiles and metric invocation follow LongBench revision
`2e00731f8d0bff23dc4325161044d0ed8af94c1e`:
[metric code](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py)
and [evaluation code](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py).

Primary scores are means on a 0–1 scale; higher is better. LongBench reports
also expose `details.official_score` as the mean multiplied by 100 and rounded
to two decimal places. See the [shared contract](../contracts/text_predictions.md)
for raw-response requirements and report provenance.
