import json

from sure_eval.evaluation.scripts.run import describe_pipeline, run_task


def test_text_classification_route(tmp_path):
    refs = tmp_path / "refs.jsonl"
    hyps = tmp_path / "hyps.jsonl"
    refs.write_text(json.dumps({"instance_id": "a", "label": "positive"}) + "\n")
    hyps.write_text(json.dumps({"instance_id": "a", "status": "ok", "prediction": {"text": "label: positive"}}) + "\n")
    report = run_task("text_classification", ref_file=str(refs), hyp_file=str(hyps), output_dir=str(tmp_path))
    assert describe_pipeline("text_classification").pipeline_id == report.pipeline_id
    assert report.score == 1


def test_text_qa_route_normalizes_short_answers(tmp_path):
    refs = tmp_path / "refs.jsonl"
    hyps = tmp_path / "hyps.jsonl"
    refs.write_text(json.dumps({"instance_id": "a", "answers": ["Paris"]}) + "\n")
    hyps.write_text(json.dumps({"instance_id": "a", "status": "ok", "prediction": {"text": "The answer is Paris."}}) + "\n")
    report = run_task("text_qa", ref_file=str(refs), hyp_file=str(hyps), output_dir=str(tmp_path))
    assert report.score == 0
    hyps.write_text(json.dumps({"instance_id": "a", "status": "ok", "prediction": {"text": "Paris"}}) + "\n")
    assert run_task("text_qa", ref_file=str(refs), hyp_file=str(hyps), output_dir=str(tmp_path)).score == 1


def test_qa_ignores_symbol_aliases_when_text_alias_exists():
    from sure_eval.evaluation.nodes.scoring.text_qa.node import score
    import pytest

    ref = {"answers": ["🐖", "pig"]}
    assert score(ref, "pig")["score"] == 1
    assert score(ref, "")["score"] == 0
    with pytest.raises(ValueError):
        score({"answers": ["🐖"]}, "")
