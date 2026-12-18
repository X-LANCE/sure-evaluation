"""Compute ASV-constrained minimum t-DCF using the 2019 LA protocol."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sure_eval.evaluation.core.types import PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.common.sv_metrics import sorted_det_points

NODE_ID = "scoring/tdcf_asvspoof2019"
NODE_VERSION = "v1"
METRIC = "min_tdcf_asvspoof2019_la"

# ASVspoof 2019 evaluation plan, Table 2 (logical access).
PRIORS = {"target": 0.9405, "nontarget": 0.0095, "spoof": 0.05}
COSTS = {"miss_asv": 1.0, "fa_asv": 10.0, "miss_cm": 1.0, "fa_cm": 10.0}


def score_tdcf(
    cm_scores: np.ndarray, cm_labels: np.ndarray, *, asv_scores: str | Path
) -> PipelineNodeResult:
    """Score CM trials with higher scores for spoof and ASV scores for speaker matches."""
    trials = _read_asv_scores(asv_scores)
    target, nontarget, spoof = (trials[label] for label in PRIORS)

    # The 2019 reference selects the first nearest EER row in ascending score
    # order, with target trials first within a tied score.
    all_scores = np.concatenate((target, nontarget))
    order = np.argsort(all_scores, kind="stable")
    target_rejected = np.cumsum(order < target.size)
    nontarget_accepted = all_scores.size - np.arange(1, all_scores.size + 1)
    nontarget_accepted -= target.size - target_rejected
    miss = target_rejected / target.size
    fa = nontarget_accepted / nontarget.size
    eer_index = int(np.argmin(np.abs(miss - fa)))
    asv_threshold = float(all_scores[order[eer_index]])
    asv_eer = float((miss[eer_index] + fa[eer_index]) / 2)

    # The reference accepts ASV trials at or above the selected threshold.
    p_miss_asv = np.count_nonzero(target < asv_threshold) / target.size
    p_fa_asv = np.count_nonzero(nontarget >= asv_threshold) / nontarget.size
    p_miss_spoof_asv = np.count_nonzero(spoof < asv_threshold) / spoof.size
    c1 = (
        PRIORS["target"] * (COSTS["miss_cm"] - COSTS["miss_asv"] * p_miss_asv)
        - PRIORS["nontarget"] * COSTS["fa_asv"] * p_fa_asv
    )
    c2 = COSTS["fa_cm"] * PRIORS["spoof"] * (1 - p_miss_spoof_asv)
    denominator = min(c1, c2)
    if denominator <= 0:
        raise ValueError("ASVspoof 2019 t-DCF requires positive C1 and C2 for normalization")

    frr, far, thresholds = sorted_det_points(cm_scores, cm_labels)
    if thresholds.size < 4:
        raise ValueError("ASVspoof 2019 t-DCF requires at least three distinct soft CM scores")
    tdcf = c1 * frr + c2 * far
    index = int(np.argmin(tdcf))
    raw = float(tdcf[index])
    return PipelineNodeResult(
        stage="scoring",
        node_id=NODE_ID,
        version=NODE_VERSION,
        details={
            "metric": METRIC,
            "result": {
                "metric_name": METRIC,
                "score": raw / denominator,
                "unit": "normalized_cost",
                "raw_min_tdcf": raw,
                "normalization_factor": denominator,
                "priors": PRIORS.copy(),
                "costs": COSTS.copy(),
                "c1": c1,
                "c2": c2,
                "asv": {
                    "trial_counts": {label: scores.size for label, scores in trials.items()},
                    "threshold": asv_threshold,
                    "eer_percent": asv_eer * 100,
                    "p_miss": p_miss_asv,
                    "p_fa": p_fa_asv,
                    "p_miss_spoof": p_miss_spoof_asv,
                },
                "far_percent": float(far[index] * 100),
                "frr_percent": float(frr[index] * 100),
                "threshold": float(thresholds[index]) if index else None,
                "decision_rule": "reject_if_score_gte_threshold" if index else "accept_all",
            },
        },
        internal_stages=("asv_eer_operating_point", "cm_det_curve", "minimum_tandem_cost"),
    )


def _read_asv_scores(path: str | Path) -> dict[str, np.ndarray]:
    rows: dict[str, list[float]] = {label: [] for label in PRIORS}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields:
                continue
            location = f"{path}:{line_number}"
            if len(fields) != 3 or fields[1] not in rows:
                raise ValueError(f"{location}: expected ASV source, class and score")
            try:
                score = float(fields[2])
            except ValueError as exc:
                raise ValueError(f"{location}: ASV score must be finite") from exc
            if not math.isfinite(score):
                raise ValueError(f"{location}: ASV score must be finite")
            rows[fields[1]].append(score)
    if not all(rows.values()):
        raise ValueError("ASV score file requires target, nontarget and spoof trials")
    return {label: np.asarray(scores, dtype=np.float64) for label, scores in rows.items()}
