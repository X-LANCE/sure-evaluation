from sure_eval.evaluation.core.types import EvaluationFiles, EvaluationReport, PipelineNodeResult
from sure_eval.evaluation.nodes.scoring.numeric_exact_match.node import read_rows
from sure_eval.evaluation.nodes.scoring.text_summarization.node import score


def evaluate_longbench(ref_file: str, hyp_file: str, *, profile: str):
    from sure_eval.evaluation.nodes.scoring.longbench_rouge_l.node import score as score_longbench
    from sure_eval.evaluation.tasks._longbench import evaluate_longbench_files

    return evaluate_longbench_files(
        ref_file, hyp_file, task="text_summarization", node_id="scoring/longbench_rouge_l",
        metric="rouge_l", profile=profile, profiles=("multi_news", "gov_report", "samsum"),
        scorer=score_longbench,
    )


def evaluate(ref_file: str, hyp_file: str):
    refs, hyps = read_rows(ref_file), read_rows(hyp_file)
    if not refs or refs.keys() != hyps.keys():
        raise ValueError("Reference and prediction ID sets must match and be nonempty")
    items = []
    for key, ref in refs.items():
        row = hyps[key]
        if row.get("status") not in {"ok", "error"}:
            raise ValueError(f"Unknown prediction status: {key}")
        text = row["prediction"]["text"] if row.get("status") == "ok" else ""
        if row.get("protocol") == "reasoning_v1" and "</think>" not in text:
            text = ""
        text = text.rsplit("</think>", 1)[-1].strip()
        items.append({"instance_id": key, **score(ref, text)})
    return EvaluationReport(
        task="text_summarization", language="n/a", metric="rouge_l",
        pipeline_id="text_summarization.any.rouge_l.text_summarization_v1",
        score=sum(item["score"] for item in items) / len(items),
        computation_node_ids=("scoring/text_summarization",),
        pipeline_trace=(PipelineNodeResult("scoring", "scoring/text_summarization", "v1"),),
        input_files=EvaluationFiles.from_ref_hyp(ref_file, hyp_file),
        details={"total": len(items), "items": items},
    )
