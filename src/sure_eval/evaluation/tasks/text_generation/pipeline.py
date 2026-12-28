from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.numeric_exact_match.node import score
from sure_eval.evaluation.text_verifier import scored_items, verifier_summary
from sure_eval.evaluation.text_profiles import validate_text_profile_from_refs
from sure_eval.evaluation.nodes.scoring.multiple_choice_accuracy import node as choice
from sure_eval.evaluation.nodes.scoring.ifeval_strict import node as ifeval
from sure_eval.evaluation.nodes.scoring.paragraph_retrieval import node as retrieval


def evaluate(ref_file, hyp_file, require_complete_profile=False):
    items = score(ref_file, hyp_file)
    profile_validation = validate_text_profile_from_refs(
        "numeric_exact_match", ref_file, task="text_generation",
        require_complete=require_complete_profile,
    )
    correct = sum(i["correct"] for i in items)
    node = "scoring/numeric_exact_match"
    return EvaluationReport(task="text_generation", language="n/a", metric="numeric_exact_match",
                            pipeline_id="text_generation.any.numeric_exact_match.numeric_exact_match_v1",
                            score=correct / len(items), computation_node_ids=(node,),
                            pipeline_trace=(PipelineNodeResult("scoring", node, "v1"),),
                            input_files=EvaluationFiles.from_ref_hyp(ref_file, hyp_file),
                            details={"correct": correct, "total": len(items), "items": items,
                                     "verifier": verifier_summary(items),
                                     "profile_validation": profile_validation})


def _evaluate(ref_file, hyp_file, metric, scorer, require_complete_profile=False):
    items = scored_items(ref_file, hyp_file, metric, scorer)
    profile_validation = validate_text_profile_from_refs(
        metric, ref_file, task="text_generation",
        require_complete=require_complete_profile,
    )
    details = {"total": len(items), "items": items, "verifier": verifier_summary(items),
               "profile_validation": profile_validation}
    if metric == "multiple_choice_accuracy":
        details["formatted_accuracy"] = sum(i["formatted_correct"] for i in items) / len(items)
        details["formatted_parsed"] = sum(i["formatted_extracted"] is not None for i in items)
    if metric == "ifeval_strict":
        details["verifier"]["official_random_seed"] = ifeval.SEED
        details["verifier"]["random_seed_scope"] = "report_in_reference_order"
        details["prompt_loose"] = sum(i["loose"] for i in items) / len(items)
        for mode in ("strict", "loose"):
            checks = [passed for item in items for passed in item[f"{mode}_checks"]]
            details[f"instruction_{mode}"] = sum(checks) / len(checks)
    node = f"scoring/{metric}"
    return EvaluationReport(task="text_generation", language="n/a", metric=metric,
                            pipeline_id=f"text_generation.any.{metric}.{metric}_v1",
                            score=sum(i["score"] for i in items) / len(items),
                            computation_node_ids=(node,), pipeline_trace=(PipelineNodeResult("scoring", node, "v1"),),
                            input_files=EvaluationFiles.from_ref_hyp(ref_file, hyp_file), details=details)


def multiple_choice_accuracy(ref_file, hyp_file, require_complete_profile=False):
    return _evaluate(ref_file, hyp_file, "multiple_choice_accuracy", choice.score, require_complete_profile)


def paragraph_retrieval(ref_file, hyp_file, require_complete_profile=False):
    return _evaluate(ref_file, hyp_file, "paragraph_retrieval", retrieval.score, require_complete_profile)


def ifeval_strict(ref_file, hyp_file, require_complete_profile=False):
    return _evaluate(ref_file, hyp_file, "ifeval_strict", ifeval.report_scorer(), require_complete_profile)
