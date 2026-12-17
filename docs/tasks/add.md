# ADD — Audio Deepfake Detection

ADD evaluates one saved detection score per audio clip. The route is
language-independent and uses the base Python environment.

## Inputs

Provide two UTF-8 JSONL files with matching unique, non-empty string keys.
References have a `label` of `bonafide` or `spoof`. Predictions have a finite
numeric `score` either at the top level or inside `result`. Higher scores
indicate spoof. Both classes must be present. Scores do not need to be
probabilities. The evaluator checks exact key coverage and matches rows by key.

## Metric and route

The default metric is `eer`, reported in percent (lower is better). The node
sweeps score thresholds over the full input dataset, treating `spoof` as
positive. False alarms are divided by the number of bonafide clips, and misses
by the number of spoof clips. Tied scores are accepted together. It uses the DET
intersection, with linear interpolation between points when needed. The
reported threshold is descriptive and may be interpolated.

For a source with higher scores for bona fide speech, negate the source scores
when preparing the prediction JSONL. Record that conversion and the original
model and dataset split alongside the evaluation. ASVspoof 2021 selects the
nearest DET point. This route interpolates crossings and groups tied scores.
Report each result with its scoring method when comparing with
[the official ASVspoof scorer](https://github.com/asvspoof-challenge/2021/blob/main/eval-package/eval_metrics.py).

The exact route is `add.any.eer.det_eer_v1`. Its computation node is
[`scoring/det_eer`](../../src/sure_eval/evaluation/nodes/scoring/det_eer/README.md).
This route evaluates clip-level scores. Segment localization and challenge-specific
metrics require distinct contracts or routes. Compare scores on the same dataset
and protocol with the same pipeline ID.

## Run the example

```bash
sure-eval metric routes add --metric eer --json
sure-eval metric describe add --pipeline-id add.any.eer.det_eer_v1 --output add.json
sure-eval metric run --pipeline add.json --reference-jsonl examples/readme/add_reference.jsonl --sample-output examples/readme/add_scores.jsonl --output-dir add-report
```

The four-clip example yields 50% EER at threshold 0.8. Both `report.json` and
`pipeline_description.json` identify the route. The report includes the EER,
threshold, interpolation method, and counts for both classes.
