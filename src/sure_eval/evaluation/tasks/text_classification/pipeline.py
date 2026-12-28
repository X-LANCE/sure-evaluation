from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.text_classification.node import score
from sure_eval.evaluation.text_verifier import scored_items, verifier_summary
from sure_eval.evaluation.text_profiles import validate_text_profile_from_refs


def evaluate_longbench(ref_file: str, hyp_file: str, *, profile: str):
    from sure_eval.evaluation.nodes.scoring.longbench_classification.node import score as score_longbench
    from sure_eval.evaluation.tasks._longbench import evaluate_longbench_files

    return evaluate_longbench_files(
        ref_file, hyp_file, task="text_classification", node_id="scoring/longbench_classification",
        metric="accuracy", profile=profile, profiles=("trec", "lsht"), scorer=score_longbench,
    )


def evaluate(ref_file: str, hyp_file: str, require_complete_profile: bool = False):
    items = scored_items(ref_file, hyp_file, "accuracy", score)
    profile_validation = validate_text_profile_from_refs(
        "accuracy", ref_file, task="text_classification",
        require_complete=require_complete_profile,
    )
    return EvaluationReport(
        task="text_classification", language="n/a", metric="accuracy",
        pipeline_id="text_classification.any.accuracy.text_classification_v1",
        score=sum(item["score"] for item in items) / len(items),
        computation_node_ids=("scoring/text_classification",),
        pipeline_trace=(PipelineNodeResult("scoring", "scoring/text_classification", "v1"),),
        input_files=EvaluationFiles.from_ref_hyp(ref_file, hyp_file),
        details={"total": len(items), "items": items, "verifier": verifier_summary(items),
                 "profile_validation": profile_validation},
    )
