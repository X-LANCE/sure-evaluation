"""OCRBench score task route."""

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.ocrbench_score import score_ocrbench_samples
from sure_eval.evaluation.pipeline_identity import (
    build_atomic_pipeline_id,
    component_trace_ids,
    conversion_component,
    node_component,
)
from sure_eval.evaluation.vision_profiles import validate_vision_profile
from sure_eval.evaluation.vision_samples import read_vision_predictions_jsonl, read_vision_samples_jsonl

_CONTRACT = MetricInputContract(metric_id="scoring/ocrbench_score", required_roles=("samples_jsonl", "predictions_jsonl"), row_format="vision_samples_jsonl_plus_predictions_jsonl", alignment_key="sample_id", aggregation="multi_reference_ocr_accuracy", purpose="OCRBench_test_score")


def evaluate_ocrbench_files(
    *,
    samples_jsonl: str,
    predictions_jsonl: str,
    metric: str = "ocrbench_score",
    require_complete_profile: bool = False,
) -> EvaluationReport:
    if metric.strip().lower() != "ocrbench_score":
        raise ValueError(f"Unsupported OCRBench metric: {metric}")
    files = EvaluationFiles(roles={"samples_jsonl": samples_jsonl, "predictions_jsonl": predictions_jsonl})
    _CONTRACT.validate(files)
    samples = read_vision_samples_jsonl(samples_jsonl)
    profile_validation = validate_vision_profile("ocrbench", samples)
    if require_complete_profile and not profile_validation["complete"]:
        raise ValueError(f"Incomplete OCRBench profile: {profile_validation['issues']}")
    result = score_ocrbench_samples(samples, read_vision_predictions_jsonl(predictions_jsonl))
    components = (
        conversion_component("vision_ocrbench_test"),
        node_component("scoring/ocrbench_score"),
    )
    pipeline_id = build_atomic_pipeline_id("ocrbench", "any", "ocrbench_score", components)
    return EvaluationReport(task="OCRBench", language="n/a", metric="ocrbench_score", score=float(result.details["score"]), pipeline_id=pipeline_id, pipeline_trace=(result,), input_contract=_CONTRACT, input_files=files, computation_node_ids=component_trace_ids(components), details={"primary_score": "score", "scoring_result": result.details, "input_contract": _CONTRACT.as_dict(), "input_files": files.as_dict(), "profile_validation": profile_validation})
