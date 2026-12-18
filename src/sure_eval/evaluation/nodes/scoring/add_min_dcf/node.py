"""Score the minimum detection cost over realizable ADD thresholds."""

from __future__ import annotations

import math

import numpy as np

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.common.sv_metrics import sorted_det_points

NODE_ID = "scoring/add_min_dcf"
NODE_VERSION = "v1"


def score_min_dcf(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    p_bonafide: float,
    c_frr: float,
    c_far: float,
    normalize: bool,
) -> PipelineNodeResult:
    """Use label 1 and higher scores for spoof clips."""
    p_bonafide = _positive_number("p_bonafide", p_bonafide)
    if p_bonafide >= 1.0:
        raise ValueError("p_bonafide must be strictly between 0 and 1")
    c_frr = _positive_number("c_frr", c_frr)
    c_far = _positive_number("c_far", c_far)
    if type(normalize) is not bool:
        raise ValueError("normalize must be a boolean")

    p_spoof = 1.0 - p_bonafide
    reject_cost = p_bonafide * c_frr
    accept_cost = p_spoof * c_far
    baseline_cost = min(reject_cost, accept_cost)
    if baseline_cost == 0.0:
        raise ValueError("Prior-weighted costs must be representable as positive floats")

    # The DET helper treats spoof as positive, so its false alarm rate is ADD FRR.
    frr, far, thresholds = sorted_det_points(scores, labels)
    costs = reject_cost * frr + accept_cost * far
    index = int(np.argmin(costs))
    raw_min_dcf = float(costs[index])
    normalization_factor = baseline_cost if normalize else 1.0
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details={
            "metric": "min_dcf",
            "result": {
                "metric_name": "min_dcf",
                "score": raw_min_dcf / normalization_factor,
                "unit": "normalized_cost" if normalize else "cost",
                "raw_min_dcf": raw_min_dcf,
                "p_bonafide": p_bonafide,
                "p_spoof": p_spoof,
                "c_frr": c_frr,
                "c_far": c_far,
                "normalized": normalize,
                "normalization_factor": normalization_factor,
                "far_percent": float(far[index] * 100.0),
                "frr_percent": float(frr[index] * 100.0),
                "threshold": float(thresholds[index]) if index else None,
                "decision_rule": "reject_if_score_gte_threshold" if index else "accept_all",
            },
        },
        internal_stages=("det_curve", "minimum_detection_cost"),
    )


def _positive_number(name: str, value: float) -> float:
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number) and number > 0.0:
                return number
    raise ValueError(f"{name} must be a positive finite number")
