# DET operating point rates

This in-process NumPy node reports ADD FAR at FRR ≤ 1% or FRR at FAR ≤ 1%.
It consumes aligned finite spoof scores and binary labels (spoof is 1).
Higher scores indicate spoof. At a finite threshold, reject scores greater
than or equal to the threshold. All equal scores get the same decision.

The score is the lowest attainable value of the requested rate under the
constraint, expressed as a percentage. If several operating points give the
same result, choose the one with the lowest achieved constrained rate. The
report includes both achieved rates and the selected threshold. The accept-all
endpoint uses a null threshold and `decision_rule: accept_all`.

Each class must appear in the input. With few samples, the allowed rate can
be coarser than 1%, and the reported constrained rate can be below the limit.
The operating point is estimated on the input set. Deployment thresholds
should be calibrated on a separate set.
