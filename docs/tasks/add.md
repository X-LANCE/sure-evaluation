# ADD — Audio Deepfake Detection

ADD evaluates one saved detection score per audio clip. The route is
language-independent and uses the base Python environment.

## Inputs

Provide two UTF-8 JSONL files with matching unique, non-empty string keys.
References have a `label` of `bonafide` or `spoof`. Predictions have a finite
numeric `score` either at the top level or inside `result`. Higher scores
indicate spoof. Both classes must be present. Scores do not need to be
probabilities. The evaluator checks exact key coverage and matches rows by key.

## Metrics and routes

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

| Metric | Exact route | Dataset-level score |
| --- | --- | --- |
| `far_at_frr_1pct` | `add.any.far_at_frr_1pct.det_rate_v1` | Lowest percent of accepted spoof clips with at most 1% of bona fide clips rejected |
| `frr_at_far_1pct` | `add.any.frr_at_far_1pct.det_rate_v1` | Lowest percent of rejected bona fide clips with at most 1% of spoof clips accepted |

Both routes reuse the same JSONL inputs and select a realizable threshold, with
tied scores handled together. Reports include the achieved FAR and FRR, which
are percentages of spoof and bona fide clips respectively. The 1% label is the
upper bound. With small datasets, an exactly 1% point can be unavailable.
See [`scoring/det_rate`](../../src/sure_eval/evaluation/nodes/scoring/det_rate/README.md).

### Configurable minDCF

The `add.any.min_dcf.add_min_dcf_v1` route minimizes
`p_bonafide × c_frr × FRR + (1 − p_bonafide) × c_far × FAR` across the same
realizable thresholds, using FAR and FRR as fractions.
Set all four values in `run_args.min_dcf` in the pipeline JSON generated
by `metric describe`. The following values are illustrative.

```json
{
  "p_bonafide": 0.8,
  "c_frr": 1.0,
  "c_far": 1.0,
  "normalize": true
}
```

`p_bonafide` must be strictly between zero and one. The spoof prior is
`1 - p_bonafide`. Both costs must be positive finite numbers. With
`normalize: true`, the score is the minimum cost divided by the cheaper
of accepting every clip and rejecting every clip. Use `false` to report
the raw minimum cost. The report includes the priors, costs, normalization
factor, raw minimum cost, threshold, and achieved FAR and FRR in percent.
If costs tie, the highest threshold wins. Accepting every clip is reported
with a `null` threshold and the `accept_all` decision rule. At a finite
threshold, a score at or above the threshold is rejected.

```bash
sure-eval metric describe add --metric min_dcf --output add-min-dcf.json
# Fill run_args.min_dcf in add-min-dcf.json before running.
sure-eval metric run --pipeline add-min-dcf.json --reference-jsonl examples/readme/add_reference.jsonl --sample-output examples/readme/add_scores.jsonl --output-dir add-min-dcf-report
```

### ASVspoof 2019 LA tandem DCF

The `add.any.min_tdcf_asvspoof2019_la.tdcf_asvspoof2019_v1` route computes the
minimum normalized t-DCF from ASVspoof 2019, evaluation plan §5.1 and Table 2.
The priors for target, nontarget and spoof are 0.9405, 0.0095 and 0.05.
The miss and false-accept costs are 1 and 10 for both ASV and the
countermeasure. The route reports the ASV operating threshold and error rates,
the weights C1 and C2, and the best countermeasure threshold and error rates.
The 2019 cost uses `C1 × FRR + C2 × FAR` divided by `min(C1, C2)`.
See the [official evaluation plan](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf#page=8).

Pass the ASV score file for the same LA split as the CM scores. Each ASV line
has three whitespace-separated columns (source, class, score). Class is
`target`, `nontarget`, or `spoof`. Higher ASV scores indicate a speaker match.
Convert the CM protocol and scores to the ADD JSONL format above. Negate
ASVspoof CM scores that assign higher values to bona fide speech. CM inputs
need at least three distinct scores. The threshold sweep keeps tied CM scores
together, so its points are all achievable with a single threshold.

```bash
sure-eval metric describe add --metric min_tdcf_asvspoof2019_la --output add-tdcf.json
sure-eval metric run --pipeline add-tdcf.json --reference-jsonl cm-reference.jsonl --sample-output cm-scores.jsonl --asv-scores ASVspoof2019.LA.asv.eval.gi.trl.scores.txt --output-dir add-tdcf-report
```

Compare scores on the same dataset and protocol with the same pipeline ID.

## Run the example

```bash
sure-eval metric routes add --metric eer --json
sure-eval metric describe add --pipeline-id add.any.eer.det_eer_v1 --output add.json
sure-eval metric run --pipeline add.json --reference-jsonl examples/readme/add_reference.jsonl --sample-output examples/readme/add_scores.jsonl --output-dir add-report
```

The four-clip example yields 50% EER at threshold 0.8. Both `report.json` and
`pipeline_description.json` identify the route. The report includes the EER,
threshold, interpolation method, and counts for both classes.
