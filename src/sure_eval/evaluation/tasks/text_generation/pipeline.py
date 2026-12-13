from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.numeric_exact_match.node import score
from sure_eval.evaluation.nodes.scoring.numeric_exact_match.node import read_rows
from sure_eval.evaluation.nodes.scoring.multiple_choice_accuracy import node as choice
from sure_eval.evaluation.nodes.scoring.ifeval_strict import node as ifeval
from sure_eval.evaluation.nodes.scoring.paragraph_retrieval import node as retrieval


def evaluate(ref_file, hyp_file):
    items = score(ref_file, hyp_file)
    correct = sum(i["correct"] for i in items)
    node = "scoring/numeric_exact_match"
    return EvaluationReport(task="text_generation", language="n/a", metric="numeric_exact_match",
                            pipeline_id="text_generation.any.numeric_exact_match.numeric_exact_match_v1",
                            score=correct / len(items), computation_node_ids=(node,),
                            pipeline_trace=(PipelineNodeResult("scoring", node, "v1"),),
                            input_files=EvaluationFiles.from_ref_hyp(ref_file, hyp_file),
                            details={"correct": correct, "total": len(items), "items": items})


def _evaluate(ref_file, hyp_file, metric, scorer):
    refs, hyps = read_rows(ref_file), read_rows(hyp_file)
    if not refs or refs.keys() != hyps.keys():
        raise ValueError("Reference and prediction ID sets must match and be nonempty")
    items = []
    for key, ref in refs.items():
        row = hyps[key]
        if row["status"] not in {"ok", "error"}:
            raise ValueError(f"Unknown prediction status: {key}")
        text = row["prediction"]["text"] if row["status"] == "ok" else ""
        if row.get("protocol") == "reasoning_v1" and "</think>" not in text:
            text = ""
        text = text.rsplit("</think>", 1)[-1].strip()
        items.append({"instance_id": key, **scorer(ref, text)})
    details = {"total": len(items), "items": items}
    if metric == "multiple_choice_accuracy":
        details["formatted_accuracy"] = sum(i["formatted_correct"] for i in items) / len(items)
        details["formatted_parsed"] = sum(i["formatted_extracted"] is not None for i in items)
    if metric == "ifeval_strict":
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


def multiple_choice_accuracy(ref_file, hyp_file):
    return _evaluate(ref_file, hyp_file, "multiple_choice_accuracy", choice.score)


def paragraph_retrieval(ref_file, hyp_file):
    return _evaluate(ref_file, hyp_file, "paragraph_retrieval", retrieval.score)


def ifeval_strict(ref_file, hyp_file):
    return _evaluate(ref_file, hyp_file, "ifeval_strict", ifeval.score)
