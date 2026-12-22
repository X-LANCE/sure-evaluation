"""MMBench CircularEval task route."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.mmbench_circular import score_mmbench_samples
from sure_eval.evaluation.pipeline_identity import (
    build_atomic_pipeline_id,
    component_trace_ids,
    conversion_component,
    node_component,
)
from sure_eval.evaluation.vision_profiles import validate_vision_profile
from sure_eval.evaluation.vision_samples import (
    read_vision_predictions_jsonl,
    read_vision_samples_jsonl,
)

_CONTRACT = MetricInputContract(
    metric_id="scoring/mmbench_circular",
    required_roles=("samples_jsonl", "predictions_jsonl", "groups_jsonl"),
    row_format="vision_samples_predictions_and_groups_jsonl",
    alignment_key="sample_id",
    aggregation="complete_group_circular_accuracy",
    purpose="MMBench_CircularEval_accuracy",
)
_NODE = "scoring/mmbench_circular"


def evaluate_mmbench_files(
    *,
    samples_jsonl: str,
    predictions_jsonl: str,
    groups_jsonl: str,
    metric: str = "circular_accuracy",
    require_complete_profile: bool = False,
) -> EvaluationReport:
    normalized_metric = metric.strip().lower()
    if normalized_metric != "circular_accuracy":
        raise ValueError(f"Unsupported MMBench metric: {metric}")
    input_files = EvaluationFiles(
        roles={
            "samples_jsonl": samples_jsonl,
            "predictions_jsonl": predictions_jsonl,
            "groups_jsonl": groups_jsonl,
        }
    )
    _CONTRACT.validate(input_files)
    samples = read_vision_samples_jsonl(samples_jsonl)
    groups = _read_objects(groups_jsonl, "MMBench groups")
    profile_validation = validate_vision_profile("mmbench", samples, groups=groups)
    if require_complete_profile and not profile_validation["complete"]:
        raise ValueError(f"Incomplete MMBench profile: {profile_validation['issues']}")
    predictions = read_vision_predictions_jsonl(predictions_jsonl)
    scoring_result = score_mmbench_samples(samples, predictions, groups)
    details = scoring_result.details
    components = (
        conversion_component("vision_mmbench_en_dev"),
        node_component(_NODE),
    )
    pipeline_id = build_atomic_pipeline_id("mmbench", "any", normalized_metric, components)
    return EvaluationReport(
        task="MMBench",
        language="n/a",
        metric=normalized_metric,
        score=float(details["circular_accuracy"]),
        pipeline_id=pipeline_id,
        pipeline_trace=(scoring_result,),
        input_contract=_CONTRACT,
        input_files=input_files,
        computation_node_ids=component_trace_ids(components),
        details={
            "primary_score": "circular_accuracy",
            "scoring_result": details,
            "input_contract": _CONTRACT.as_dict(),
            "input_files": input_files.as_dict(),
            "profile_validation": profile_validation,
        },
    )


def _read_objects(path: str, label: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{label} line {line_no} must be a JSON object")
            result.append(value)
    return result
