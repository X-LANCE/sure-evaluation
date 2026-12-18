"""Evaluate one binary deepfake-detection score per audio clip."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.add_min_dcf.node import score_min_dcf
from sure_eval.evaluation.nodes.scoring.det_eer.node import score_eer
from sure_eval.evaluation.nodes.scoring.det_rate.node import score_det_rate
from sure_eval.evaluation.nodes.scoring.tdcf_asvspoof2019.node import METRIC as TDCF_METRIC
from sure_eval.evaluation.nodes.scoring.tdcf_asvspoof2019.node import score_tdcf
from sure_eval.evaluation.pipeline_identity import build_atomic_pipeline_id, node_component

_CONTRACT = MetricInputContract(
    metric_id="task/add_clip_scores",
    required_roles=("reference_jsonl", "sample_output"),
    row_format="add_clip_scores_jsonl",
    aggregation="dataset_eer",
    purpose="audio_deepfake_detection_clip_eer",
)
_LABELS = {"bonafide": 0, "spoof": 1}
_RATE_METRICS = {"far_at_frr_1pct", "frr_at_far_1pct"}
_RATE_CONTRACT = replace(
    _CONTRACT,
    metric_id="task/add_det_operating_point",
    aggregation="dataset_det_operating_point",
    purpose="audio_deepfake_detection_operating_point",
)
_DCF_CONTRACT = replace(
    _CONTRACT,
    metric_id="task/add_detection_cost",
    aggregation="dataset_min_dcf",
    purpose="audio_deepfake_detection_cost",
)
_DCF_PARAMETERS = {"p_bonafide", "c_frr", "c_far", "normalize"}
_TDCF_CONTRACT = replace(
    _CONTRACT,
    metric_id="task/add_asvspoof2019_la",
    required_roles=(*_CONTRACT.required_roles, "asv_scores"),
    row_format="add_clip_scores_jsonl_plus_asvspoof2019_asv_scores",
    aggregation="dataset_min_tdcf",
    purpose="asvspoof2019_la_tandem_detection_cost",
)


def evaluate_add_files(
    reference_jsonl: str,
    sample_output: str,
    *,
    metric: str = "eer",
    min_dcf: dict[str, float | bool] | None = None,
    asv_scores: str | None = None,
) -> EvaluationReport:
    """Align clip labels and scores by key and compute a dataset-level metric."""
    if min_dcf is not None and metric != "min_dcf":
        raise ValueError("min_dcf parameters require the ADD min_dcf metric")
    if asv_scores is not None and metric != TDCF_METRIC:
        raise ValueError(f"asv_scores requires the ADD {TDCF_METRIC} metric")
    if metric == "min_dcf":
        if not isinstance(min_dcf, dict) or min_dcf.keys() != _DCF_PARAMETERS:
            raise ValueError("min_dcf requires exactly p_bonafide, c_frr, c_far and normalize")
        contract = _DCF_CONTRACT
    elif metric == "eer" or metric in _RATE_METRICS:
        contract = _CONTRACT if metric == "eer" else _RATE_CONTRACT
    elif metric == TDCF_METRIC:
        contract = _TDCF_CONTRACT
    else:
        raise ValueError(f"Unsupported ADD metric: {metric!r}")
    roles = {"reference_jsonl": reference_jsonl, "sample_output": sample_output}
    if asv_scores is not None:
        roles["asv_scores"] = asv_scores
    files = EvaluationFiles(roles)
    contract.validate(files)
    references = _read_rows(reference_jsonl, field="label")
    predictions = _read_rows(sample_output, field="score")
    missing = references.keys() - predictions.keys()
    extra = predictions.keys() - references.keys()
    if missing or extra:
        raise ValueError(
            f"ADD sample keys differ: {len(missing)} missing predictions "
            f"(examples: {sorted(missing)[:5]}), {len(extra)} unexpected predictions "
            f"(examples: {sorted(extra)[:5]})"
        )

    labels = np.array([_LABELS[label] for label in references.values()], dtype=np.uint8)
    spoof_count = int(np.count_nonzero(labels))
    if not 0 < spoof_count < len(labels):
        raise ValueError("ADD evaluation requires both bonafide and spoof references")

    scores = np.array([predictions[key] for key in references], dtype=np.float64)
    if asv_scores is not None:
        node_result = score_tdcf(scores, labels, asv_scores=asv_scores)
    elif min_dcf is not None:
        node_result = score_min_dcf(scores, labels, **min_dcf)
    elif metric == "eer":
        node_result = score_eer(scores, labels)
    else:
        node_result = score_det_rate(scores, labels, metric=metric)
    node_id = node_result.node_id
    result = dict(node_result.details["result"])
    result.setdefault("unit", "percent")
    return EvaluationReport(
        task="ADD",
        language="n/a",
        metric=metric,
        score=result["score"],
        pipeline_id=build_atomic_pipeline_id("add", "any", metric, (node_component(node_id),)),
        pipeline_trace=(node_result,),
        input_contract=contract,
        input_files=files,
        computation_node_ids=(node_id,),
        details={
            "results": {metric: result},
            "input_summary": {
                "num_samples": len(labels),
                "num_bonafide": len(labels) - spoof_count,
                "num_spoof": spoof_count,
                "higher_scores_indicate": "spoof",
            },
        },
    )


def _read_rows(path: str, *, field: str) -> dict:
    rows = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON ({exc.msg})") from exc
            key = row.get("key") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{location}: expected an object with a non-empty string key")
            if key in rows:
                raise ValueError(f"{location}: duplicate ADD key {key!r}")
            if field == "label":
                value = row.get("label")
                if not isinstance(value, str) or value not in _LABELS:
                    raise ValueError(f"{location}: label must be bonafide or spoof")
            else:
                payload = row.get("result", row)
                value = payload.get("score") if isinstance(payload, dict) else None
                try:
                    valid_score = type(value) in (int, float) and math.isfinite(value)
                except OverflowError:
                    valid_score = False
                if not valid_score:
                    raise ValueError(f"{location}: score must be a finite JSON number")
            rows[key] = value
    if not rows:
        raise ValueError(f"{path}: expected at least one ADD row")
    return rows
