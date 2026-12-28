from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.text_qa.node import score
from sure_eval.evaluation.text_verifier import scored_items, verifier_summary
from sure_eval.evaluation.text_profiles import validate_text_profile_from_refs


def evaluate_longbench(ref_file: str, hyp_file: str, *, profile: str):
    from sure_eval.evaluation.nodes.scoring.longbench_qa.node import score as score_longbench
    from sure_eval.evaluation.tasks._longbench import evaluate_longbench_files

    return evaluate_longbench_files(
        ref_file, hyp_file, task="text_qa", node_id="scoring/longbench_qa", metric="f1",
        profile=profile, profiles=("multifieldqa_en", "triviaqa"), scorer=score_longbench,
    )


def evaluate(ref_file: str, hyp_file: str, require_complete_profile: bool = False):
    items = scored_items(ref_file, hyp_file, "exact_match", score)
    profile_validation = validate_text_profile_from_refs(
        "exact_match", ref_file, task="text_qa",
        require_complete=require_complete_profile,
    )
    return EvaluationReport(
        task="text_qa", language="n/a", metric="exact_match",
        pipeline_id="text_qa.any.exact_match.text_qa_v1",
        score=sum(item["score"] for item in items) / len(items),
        computation_node_ids=("scoring/text_qa",),
        pipeline_trace=(PipelineNodeResult("scoring", "scoring/text_qa", "v1"),),
        input_files=EvaluationFiles.from_ref_hyp(ref_file, hyp_file),
        details={"total": len(items), "items": items, "verifier": verifier_summary(items),
                 "profile_validation": profile_validation},
    )
