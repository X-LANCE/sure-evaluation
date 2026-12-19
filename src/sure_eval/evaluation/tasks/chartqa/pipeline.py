"""ChartQA relaxed accuracy task route."""

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.chartqa_relaxed import score_chartqa_samples
from sure_eval.evaluation.pipeline_identity import (
    build_atomic_pipeline_id,
    component_trace_ids,
    conversion_component,
    node_component,
)
from sure_eval.evaluation.vision_profiles import validate_vision_profile
from sure_eval.evaluation.vision_samples import read_vision_predictions_jsonl, read_vision_samples_jsonl

_CONTRACT = MetricInputContract(
    metric_id="scoring/chartqa_relaxed",
    required_roles=("samples_jsonl", "predictions_jsonl"),
    row_format="vision_samples_jsonl_plus_predictions_jsonl",
    alignment_key="sample_id",
    aggregation="relaxed_numeric_and_text_accuracy",
    purpose="ChartQA_test_relaxed_accuracy",
)


def evaluate_chartqa_files(
    *,
    samples_jsonl: str,
    predictions_jsonl: str,
    metric: str = "relaxed_accuracy",
    require_complete_profile: bool = False,
) -> EvaluationReport:
    if metric.strip().lower() != "relaxed_accuracy":
        raise ValueError(f"Unsupported ChartQA metric: {metric}")
    files = EvaluationFiles(roles={"samples_jsonl": samples_jsonl, "predictions_jsonl": predictions_jsonl})
    _CONTRACT.validate(files)
    samples = read_vision_samples_jsonl(samples_jsonl)
    profile_validation = validate_vision_profile("chartqa", samples)
    if require_complete_profile and not profile_validation["complete"]:
        raise ValueError(f"Incomplete ChartQA profile: {profile_validation['issues']}")
    result = score_chartqa_samples(
        samples,
        read_vision_predictions_jsonl(predictions_jsonl),
    )
    components = (
        conversion_component("vision_chartqa_test"),
        node_component("scoring/chartqa_relaxed"),
    )
    pipeline_id = build_atomic_pipeline_id("chartqa", "any", "relaxed_accuracy", components)
    return EvaluationReport(
        task="ChartQA",
        language="n/a",
        metric="relaxed_accuracy",
        score=float(result.details["accuracy"]),
        pipeline_id=pipeline_id,
        pipeline_trace=(result,),
        input_contract=_CONTRACT,
        input_files=files,
        computation_node_ids=component_trace_ids(components),
        details={
            "primary_score": "accuracy",
            "scoring_result": result.details,
            "input_contract": _CONTRACT.as_dict(),
            "input_files": files.as_dict(),
            "profile_validation": profile_validation,
        },
    )
