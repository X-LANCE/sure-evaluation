"""DocVQA ANLS task route."""

from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, MetricInputContract
from sure_eval.evaluation.nodes.scoring.docvqa_anls import score_docvqa_samples
from sure_eval.evaluation.pipeline_identity import build_atomic_pipeline_id, component_trace_ids, node_component
from sure_eval.evaluation.vision_samples import read_vision_predictions_jsonl, read_vision_samples_jsonl

_CONTRACT = MetricInputContract(metric_id="scoring/docvqa_anls", required_roles=("samples_jsonl", "predictions_jsonl"), row_format="vision_samples_jsonl_plus_predictions_jsonl", alignment_key="sample_id", aggregation="multi_reference_anls", purpose="DocVQA_validation_anls")


def evaluate_docvqa_files(*, samples_jsonl: str, predictions_jsonl: str, metric: str = "anls") -> EvaluationReport:
    if metric.strip().lower() != "anls":
        raise ValueError(f"Unsupported DocVQA metric: {metric}")
    files = EvaluationFiles(roles={"samples_jsonl": samples_jsonl, "predictions_jsonl": predictions_jsonl})
    _CONTRACT.validate(files)
    result = score_docvqa_samples(read_vision_samples_jsonl(samples_jsonl), read_vision_predictions_jsonl(predictions_jsonl))
    components = (node_component("scoring/docvqa_anls"),)
    pipeline_id = build_atomic_pipeline_id("docvqa", "any", "anls", components)
    return EvaluationReport(task="DocVQA", language="n/a", metric="anls", score=float(result.details["anls"]), pipeline_id=pipeline_id, pipeline_trace=(result,), input_contract=_CONTRACT, input_files=files, computation_node_ids=component_trace_ids(components), details={"primary_score": "anls", "scoring_result": result.details, "input_contract": _CONTRACT.as_dict(), "input_files": files.as_dict()})
