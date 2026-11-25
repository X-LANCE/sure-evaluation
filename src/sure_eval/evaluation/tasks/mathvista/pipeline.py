"""MathVista accuracy task route."""

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.mathvista_accuracy import score_mathvista_samples
from sure_eval.evaluation.pipeline_identity import build_atomic_pipeline_id, component_trace_ids, node_component
from sure_eval.evaluation.vision_samples import read_vision_predictions_jsonl, read_vision_samples_jsonl

_CONTRACT = MetricInputContract(
    metric_id="scoring/mathvista_accuracy",
    required_roles=("samples_jsonl", "predictions_jsonl"),
    row_format="vision_samples_jsonl_plus_predictions_jsonl",
    alignment_key="sample_id",
    aggregation="answer_type_and_metadata_accuracy",
    purpose="MathVista_testmini_accuracy",
)


def evaluate_mathvista_files(*, samples_jsonl: str, predictions_jsonl: str, metric: str = "accuracy") -> EvaluationReport:
    if metric.strip().lower() != "accuracy":
        raise ValueError(f"Unsupported MathVista metric: {metric}")
    files = EvaluationFiles(roles={"samples_jsonl": samples_jsonl, "predictions_jsonl": predictions_jsonl})
    _CONTRACT.validate(files)
    result = score_mathvista_samples(read_vision_samples_jsonl(samples_jsonl), read_vision_predictions_jsonl(predictions_jsonl))
    components = (node_component("scoring/mathvista_accuracy"),)
    pipeline_id = build_atomic_pipeline_id("mathvista", "any", "accuracy", components)
    return EvaluationReport(
        task="MathVista",
        language="n/a",
        metric="accuracy",
        score=float(result.details["accuracy"]),
        pipeline_id=pipeline_id,
        pipeline_trace=(result,),
        input_contract=_CONTRACT,
        input_files=files,
        computation_node_ids=component_trace_ids(components),
        details={"primary_score": "accuracy", "scoring_result": result.details, "input_contract": _CONTRACT.as_dict(), "input_files": files.as_dict()},
    )
