"""Evaluate one binary deepfake-detection score per audio clip."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.det_eer.node import NODE_ID, score_eer
from sure_eval.evaluation.pipeline_identity import build_atomic_pipeline_id, node_component

_CONTRACT = MetricInputContract(
    metric_id="task/add_clip_scores",
    required_roles=("reference_jsonl", "sample_output"),
    row_format="add_clip_scores_jsonl",
    aggregation="dataset_eer",
    purpose="audio_deepfake_detection_clip_eer",
)
_LABELS = {"bonafide": 0, "spoof": 1}


def evaluate_add_files(reference_jsonl: str, sample_output: str) -> EvaluationReport:
    """Align clip labels and scores by key and report dataset-level EER."""
    files = EvaluationFiles({"reference_jsonl": reference_jsonl, "sample_output": sample_output})
    _CONTRACT.validate(files)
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
        raise ValueError("ADD EER requires both bonafide and spoof references")

    scores = np.array([predictions[key] for key in references], dtype=np.float64)
    node_result = score_eer(scores, labels)
    result = {**node_result.details["result"], "unit": "percent"}
    return EvaluationReport(
        task="ADD",
        language="n/a",
        metric="eer",
        score=result["score"],
        pipeline_id=build_atomic_pipeline_id("add", "any", "eer", (node_component(NODE_ID),)),
        pipeline_trace=(node_result,),
        input_contract=_CONTRACT,
        input_files=files,
        computation_node_ids=(NODE_ID,),
        details={
            "results": {"eer": result},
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
