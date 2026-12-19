"""MME task routes backed by the visual answer processor."""

from __future__ import annotations

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.mme_accuracy import score_mme_samples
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

_MME_CONTRACT = MetricInputContract(
    metric_id="scoring/mme_accuracy",
    required_roles=("samples_jsonl", "predictions_jsonl"),
    row_format="vision_samples_jsonl_plus_predictions_jsonl",
    alignment_key="sample_id",
    aggregation="single_question_and_pair_accuracy",
    purpose="MME_visual_yes_no_accuracy",
)
_MME_NODE = "scoring/mme_accuracy"
_SUPPORTED_METRICS = {"acc", "acc_plus"}


def evaluate_mme_files(
    *,
    samples_jsonl: str,
    predictions_jsonl: str,
    metric: str = "acc",
    require_complete_profile: bool = False,
) -> EvaluationReport:
    """Evaluate MME samples and model predictions."""

    normalized_metric = metric.strip().lower()
    if normalized_metric not in _SUPPORTED_METRICS:
        raise ValueError(f"Unsupported MME metric: {metric}")
    input_files = EvaluationFiles(
        roles={"samples_jsonl": samples_jsonl, "predictions_jsonl": predictions_jsonl}
    )
    _MME_CONTRACT.validate(input_files)
    samples = read_vision_samples_jsonl(samples_jsonl)
    profile_validation = validate_vision_profile("mme", samples)
    if require_complete_profile and not profile_validation["complete"]:
        raise ValueError(f"Incomplete MME profile: {profile_validation['issues']}")
    predictions = read_vision_predictions_jsonl(predictions_jsonl)
    scoring_result = score_mme_samples(samples, predictions)
    details = scoring_result.details
    score_key = normalized_metric
    components = (
        conversion_component("vision_mme_test"),
        node_component(_MME_NODE),
    )
    pipeline_id = build_atomic_pipeline_id("mme", "any", normalized_metric, components)
    return EvaluationReport(
        task="MME",
        language="n/a",
        metric=normalized_metric,
        score=float(details[score_key]),
        pipeline_id=pipeline_id,
        pipeline_trace=(scoring_result,),
        input_contract=_MME_CONTRACT,
        input_files=input_files,
        computation_node_ids=component_trace_ids(components),
        details={
            "primary_score": score_key,
            "scoring_result": details,
            "input_contract": _MME_CONTRACT.as_dict(),
            "input_files": input_files.as_dict(),
            "profile_validation": profile_validation,
        },
    )
