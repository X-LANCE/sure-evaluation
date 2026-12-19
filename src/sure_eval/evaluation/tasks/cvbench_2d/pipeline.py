"""CV-Bench 2D accuracy route."""

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.cvbench_accuracy import score_cvbench_samples
from sure_eval.evaluation.pipeline_identity import (
    build_atomic_pipeline_id,
    component_trace_ids,
    conversion_component,
    node_component,
)
from sure_eval.evaluation.vision_profiles import validate_vision_profile
from sure_eval.evaluation.vision_samples import read_vision_predictions_jsonl, read_vision_samples_jsonl

_CONTRACT = MetricInputContract(
    metric_id="scoring/cvbench_accuracy",
    required_roles=("samples_jsonl", "predictions_jsonl"),
    row_format="vision_samples_jsonl_plus_predictions_jsonl",
    alignment_key="sample_id",
    aggregation="source_macro_and_task_accuracy",
    purpose="CV-Bench_2D_accuracy",
)


def evaluate_cvbench_2d_files(
    *,
    samples_jsonl: str,
    predictions_jsonl: str,
    metric: str = "accuracy",
    require_complete_profile: bool = False,
) -> EvaluationReport:
    if metric.strip().lower() != "accuracy":
        raise ValueError(f"Unsupported CV-Bench 2D metric: {metric}")
    files = EvaluationFiles(roles={"samples_jsonl": samples_jsonl, "predictions_jsonl": predictions_jsonl})
    _CONTRACT.validate(files)
    samples = read_vision_samples_jsonl(samples_jsonl)
    profile_validation = validate_vision_profile("cvbench_2d", samples)
    if require_complete_profile and not profile_validation["complete"]:
        raise ValueError(f"Incomplete CV-Bench 2D profile: {profile_validation['issues']}")
    result = score_cvbench_samples(
        samples,
        read_vision_predictions_jsonl(predictions_jsonl),
        dimension="2D",
    )
    components = (
        conversion_component("vision_cvbench_2d"),
        node_component("scoring/cvbench_accuracy"),
    )
    pipeline_id = build_atomic_pipeline_id("cvbench_2d", "any", "accuracy", components)
    return EvaluationReport(
        task="CV-Bench-2D",
        language="n/a",
        metric="accuracy",
        score=float(result.details["source_macro_accuracy"]),
        pipeline_id=pipeline_id,
        pipeline_trace=(result,),
        input_contract=_CONTRACT,
        input_files=files,
        computation_node_ids=component_trace_ids(components),
        details={"primary_score": "source_macro_accuracy", "scoring_result": result.details, "input_contract": _CONTRACT.as_dict(), "input_files": files.as_dict(), "profile_validation": profile_validation},
    )
