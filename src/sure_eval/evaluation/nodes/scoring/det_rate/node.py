"""Score ADD error rates at realizable DET operating points."""

from __future__ import annotations

import numpy as np

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.common.sv_metrics import sorted_det_points

NODE_ID = "scoring/det_rate"
NODE_VERSION = "v1"
RATE_CAP = 0.01
_CONSTRAINTS = {"far_at_frr_1pct": "frr", "frr_at_far_1pct": "far"}


def score_det_rate(scores: np.ndarray, labels: np.ndarray, *, metric: str) -> PipelineNodeResult:
    """Minimize one error while the other is at or below 1% of its class."""
    # The DET helper's target class is spoof. Rejecting a bona fide clip
    # is FRR, and missing (accepting) a spoof clip is FAR.
    frr, far, thresholds = sorted_det_points(scores, labels)
    constrained_rate = _CONSTRAINTS[metric]
    rates = {"far": far, "frr": frr}
    constrained = rates[constrained_rate]
    objective = far if constrained_rate == "frr" else frr
    eligible = np.flatnonzero(constrained <= RATE_CAP)
    best = eligible[objective[eligible] == objective[eligible].min()]
    index = int(best[np.argmin(constrained[best])])
    threshold = float(thresholds[index]) if index else None

    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details={
            "metric": metric,
            "result": {
                "metric_name": metric,
                "score": float(objective[index] * 100.0),
                "unit": "percent",
                "far_percent": float(far[index] * 100.0),
                "frr_percent": float(frr[index] * 100.0),
                "constraint": {"rate": constrained_rate, "max_percent": RATE_CAP * 100.0},
                "threshold": threshold,
                "decision_rule": "reject_if_score_gte_threshold" if index else "accept_all",
            },
        },
        internal_stages=("det_curve", "discrete_constrained_minimum"),
    )
