# RT30 MAE

## Purpose

Reports the absolute error of the measured 30 dB reverberation decay time.

## Task Scenarios

The `RIR estimation` acoustic routes select `scoring/rt30_mae`, atomically or
in the default acoustic bundle.

## Input

The `rir_samples_jsonl` row contains `sample_id`, `prediction_rir`, and
`reference_rir`. Prediction and reference must have matching sample rates and
channel counts; NumPy arrays require `sample_rate`.

## Output

The `rt30_mae_score` is lower-is-better and measured in seconds. Per-sample
rows include predicted and reference RT30 and per-channel absolute errors.

## Versioned Computation

Node `scoring/rt30_mae`, version `v1`, starts each channel 2.5 ms before its
strongest impulse, computes the Schroeder energy decay, and
measures the time between -5 dB and -35 dB. The metric averages channel errors
within each sample and then averages samples equally.

The default remains `v1`. Select `rir.any.rt30_mae.rt30_mae_v2`
for `v2` (`rt30_mae/v2`).
Fit the normalized Schroeder decay by least squares on points between −5
and −35 dB and report −60/slope in seconds. Require the full range and at
least two distinct decay levels. No T20 fallback.

See [RIR score migration](../../../../../../docs/tasks/rir.md#versioned-scoring)
for the comparison protocol and fixed examples.

## Runtime and Assets

The node runs in-process with NumPy and the optional audio loader. It has no
checkpoint, binary, or node-local environment.

## Source and References

Local SURE RIR implementation following the Rec-BIR decay protocol in
`tasks/rir/metrics.py`.

## Limitations

Every channel must have a defined metric estimate. An unscorable channel
fails the evaluation with its sample and channel identified; it is never
silently omitted from the mean.

Inputs need a valid 30 dB decay interval. The estimator uses the preprocessed
RIR decay and does not infer a room noise floor.
