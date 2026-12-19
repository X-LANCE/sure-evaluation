"""MMMU accuracy task route."""

from __future__ import annotations

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.mmmu_accuracy import score_mmmu_samples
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
    metric_id="scoring/mmmu_accuracy",
    required_roles=("samples_jsonl", "predictions_jsonl"),
    row_format="vision_samples_jsonl_plus_predictions_jsonl",
    alignment_key="sample_id",
    aggregation="domain_subject_and_question_type_accuracy",
    purpose="MMMU_visual_knowledge_accuracy",
)
_NODE = "scoring/mmmu_accuracy"


def evaluate_mmmu_files(
    *,
    samples_jsonl: str,
    predictions_jsonl: str,
    metric: str = "accuracy",
    require_complete_profile: bool = False,
) -> EvaluationReport:
    normalized_metric = metric.strip().lower()
    if normalized_metric != "accuracy":
        raise ValueError(f"Unsupported MMMU metric: {metric}")
    input_files = EvaluationFiles(
        roles={"samples_jsonl": samples_jsonl, "predictions_jsonl": predictions_jsonl}
    )
    _CONTRACT.validate(input_files)
    samples = read_vision_samples_jsonl(samples_jsonl)
    profile_validation = validate_vision_profile("mmmu", samples)
    if require_complete_profile and not profile_validation["complete"]:
        raise ValueError(f"Incomplete MMMU profile: {profile_validation['issues']}")
    predictions = read_vision_predictions_jsonl(predictions_jsonl)
    scoring_result = score_mmmu_samples(samples, predictions)
    details = scoring_result.details
    components = (
        conversion_component("vision_mmmu_validation"),
        node_component(_NODE),
    )
    pipeline_id = build_atomic_pipeline_id("mmmu", "any", normalized_metric, components)
    return EvaluationReport(
        task="MMMU",
        language="n/a",
        metric=normalized_metric,
        score=float(details["accuracy"]),
        pipeline_id=pipeline_id,
        pipeline_trace=(scoring_result,),
        input_contract=_CONTRACT,
        input_files=input_files,
        computation_node_ids=component_trace_ids(components),
        details={
            "primary_score": "accuracy",
            "scoring_result": details,
            "input_contract": _CONTRACT.as_dict(),
            "input_files": input_files.as_dict(),
            "profile_validation": profile_validation,
        },
    )
