# DET EER

## Purpose

`scoring/det_eer` computes equal error rate from aligned scores and binary
labels for speaker verification or audio deepfake detection. It reports the
operating point where miss and false alarm rates are equal.

## Task Scenarios

- SV EER: `sv.any.eer.cosine_trial_scores_v1.det_eer_v1`.
- ADD EER: `add.any.eer.det_eer_v1`.

## Input

- Schema: `scores_plus_binary_labels`.
- Inputs are one-dimensional score and label arrays with equal non-zero length.
- Labels must be binary: `1` for the positive class and `0` for the negative class.
- Both classes are required, and scores must be finite.

## Output

- Schema: `eer_report`.
- Report fields include `metric_name`, `score`, `eer_percent`, `threshold`, and
  `interpolation`.
- EER is reported as a percentage; lower scores are better.

## Versioned Computation

- Node id: `scoring/det_eer`.
- Version: `v1`.
- Scores are sorted in descending order with stable tie handling to construct
  miss and false-alarm rates at distinct thresholds.
- Exact DET crossings are used directly. Otherwise, the first crossing is
  linearly interpolated; if no crossing exists, the closest DET point is used.
- Internal stages:
  - `det_curve`
  - `crossing_interpolation`

## Runtime and Assets

- Runtime: `in_process`.
- Dependency: NumPy from the base package.
- No model checkpoint, external binary, network access, or node-local setup is
  required.

## Source and References

- Local implementation:
  `src/sure_eval/evaluation/nodes/scoring/det_eer/node.py`.
- Shared DET implementation:
  `src/sure_eval/evaluation/nodes/scoring/common/sv_metrics.py`.

## Limitations

- Trial weights, calibration, confidence intervals, and condition-level
  breakdowns are not implemented.
- The reported threshold is in the same score domain as the input scorer.
