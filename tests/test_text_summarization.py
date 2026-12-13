import json

import pytest

from sure_eval.evaluation.scripts.run import describe_pipeline, run_task


def test_rouge_l_route_and_perfect_score(tmp_path):
    refs = tmp_path / "refs.jsonl"
    hyps = tmp_path / "hyps.jsonl"
    refs.write_text(json.dumps({"instance_id": "a", "summary": "A short summary."}) + "\n")
    hyps.write_text(json.dumps({"instance_id": "a", "status": "ok", "prediction": {"text": "A short summary."}}) + "\n")
    report = run_task("text_summarization", ref_file=str(refs), hyp_file=str(hyps), output_dir=str(tmp_path))
    assert report.pipeline_id == describe_pipeline("text_summarization").pipeline_id
    assert report.score == 1.0


@pytest.mark.parametrize("reference", [{}, {"summary": None}, {"summary": []},
                                       {"summary": 12}, {"summary": ""}, {"summary": " "}])
def test_invalid_summary_reference_is_rejected(reference):
    from sure_eval.evaluation.nodes.scoring.text_summarization.node import score

    with pytest.raises(ValueError, match="summary string"):
        score(reference, "None")
