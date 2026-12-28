"""Exercise exact LongBench route selection through the public CLI and reports."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sure_eval.cli import app


REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
ROUTES = [
    ("text_qa", "f1", "longbench_qa", "multifieldqa_en", {"answers": ["cat"]}, "cat dog", 2 / 3),
    ("text_qa", "f1", "longbench_qa", "triviaqa", {"answers": ["cat"]}, "\ncat\ndog", 1),
    ("text_classification", "accuracy", "longbench_classification", "trec",
     {"answers": ["HUM"], "all_classes": ["HUM", "LOC"]}, "HUM LOC", 0.5),
    ("text_classification", "accuracy", "longbench_classification", "lsht",
     {"answers": ["体育"], "all_classes": ["体育", "财经"]}, "体育\n财经", 1),
    ("text_summarization", "rouge_l", "longbench_rouge_l", "multi_news",
     {"answers": ["one two"]}, "one three", 0.5),
    ("text_summarization", "rouge_l", "longbench_rouge_l", "gov_report",
     {"answers": ["one two"]}, "one three", 0.5),
    ("text_summarization", "rouge_l", "longbench_rouge_l", "samsum",
     {"answers": ["cat"]}, "\ncat\ndog", 1),
]


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _describe(tmp_path: Path, task: str, pipeline_id: str) -> Path:
    output = tmp_path / "pipeline.json"
    result = CliRunner().invoke(app, ["metric", "describe", task, "--pipeline-id", pipeline_id,
                                      "--output", str(output), "--json"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(output.read_text())["pipeline_id"] == pipeline_id
    return output


def _run(tmp_path: Path, pipeline: Path, refs: list[dict], hyps: list[dict]):
    ref_path, hyp_path = tmp_path / "refs.jsonl", tmp_path / "hyps.jsonl"
    _write_rows(ref_path, refs)
    _write_rows(hyp_path, hyps)
    return CliRunner().invoke(app, ["metric", "run", "--pipeline", str(pipeline),
                                    "--ref-file", str(ref_path), "--hyp-file", str(hyp_path),
                                    "--output-dir", str(tmp_path / "out"), "--json"])


@pytest.mark.parametrize("task,metric,node,profile,reference,prediction,expected", ROUTES)
def test_exact_longbench_route_reaches_report(tmp_path, task, metric, node, profile, reference,
                                             prediction, expected):
    if node == "longbench_rouge_l":
        pytest.importorskip("rouge")
    pipeline_id = f"{task}.any.{metric}.{node}_{profile}_v1"
    inventory = CliRunner().invoke(app, ["metric", "routes", task, "--json"])
    assert inventory.exit_code == 0, inventory.output
    assert pipeline_id in {row["pipeline_id"] for row in json.loads(inventory.output)["routes"]}
    spec = _describe(tmp_path, task, pipeline_id)
    result = _run(tmp_path, spec, [{"instance_id": "one", **reference}],
                  [{"instance_id": "one", "status": "ok", "protocol": "raw_v1",
                    "prediction": {"text": prediction}}])
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["pipeline_id"] == pipeline_id
    assert report["metric"] == metric
    assert report["score"] == pytest.approx(expected)
    assert report["computation_node_ids"] == [f"scoring/{node}"]
    assert [item["node_id"] for item in report["pipeline_trace"]] == [f"scoring/{node}"]
    details = report["details"]
    assert details["benchmark"] == "LongBench"
    assert details["profile"] == profile
    assert details["score_scale"] == "0-1"
    assert details["source_revision"] == REVISION
    assert details["official_score"] == round(100 * report["score"], 2)
    assert details["items"][0]["instance_id"] == "one"


def test_reference_order_zero_credit_and_official_scale(tmp_path):
    pipeline_id = "text_qa.any.f1.longbench_qa_multifieldqa_en_v1"
    spec = _describe(tmp_path, "text_qa", pipeline_id)
    refs = [{"instance_id": "a", "answers": ["cat"]}, {"instance_id": "b", "answers": ["dog"]}]
    # Failed inference still belongs in the denominator and must ignore its payload.
    hyps = [{"instance_id": "b", "status": "error", "prediction": {"text": "dog"}},
            {"instance_id": "a", "status": "ok", "prediction": {"text": "cat dog"}}]
    result = _run(tmp_path, spec, refs, hyps)
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["score"] == pytest.approx(1 / 3)
    assert report["details"]["official_score"] == 33.33
    assert [item["instance_id"] for item in report["details"]["items"]] == ["a", "b"]
    assert report["details"]["items"][1]["score"] == 0


@pytest.mark.parametrize("protocol", ["reasoning_v1", "unknown"])
def test_official_routes_reject_unrecorded_prediction_transformations(tmp_path, protocol):
    spec = _describe(tmp_path, "text_qa", "text_qa.any.f1.longbench_qa_triviaqa_v1")
    result = _run(tmp_path, spec, [{"instance_id": "a", "answers": ["cat"]}],
                  [{"instance_id": "a", "status": "ok", "protocol": protocol,
                    "prediction": {"text": "reasoning</think>cat"}}])
    assert result.exit_code != 0
    assert not (tmp_path / "out/report.json").exists()


@pytest.mark.parametrize("bad_prediction", [
    {"instance_id": "a", "status": "unknown", "prediction": {"text": "cat"}},
    {"instance_id": "a", "status": "ok"},
    {"instance_id": "a", "status": "ok", "prediction": {"text": None}},
    {"instance_id": "a", "status": "ok", "prediction": {"text": 42}},
    {"instance_id": "b", "status": "ok", "prediction": {"text": "cat"}},
])
def test_invalid_prediction_does_not_write_a_successful_report(tmp_path, bad_prediction):
    spec = _describe(tmp_path, "text_qa", "text_qa.any.f1.longbench_qa_multifieldqa_en_v1")
    result = _run(tmp_path, spec, [{"instance_id": "a", "answers": ["cat"]}], [bad_prediction])
    assert result.exit_code != 0
    assert not (tmp_path / "out/report.json").exists()


@pytest.mark.parametrize("task,metric,node,ref,prediction,score", [
    ("text_qa", "exact_match", "text_qa", {"answers": ["cat"]}, "cat dog", 0),
    ("text_classification", "accuracy", "text_classification", {"label": "News"}, "label: NEWS", 1),
    ("text_summarization", "rouge_l", "text_summarization", {"summary": "cat"}, "CAT!", 1),
])
def test_existing_sure_routes_keep_their_original_protocol(tmp_path, task, metric, node, ref,
                                                          prediction, score):
    pipeline_id = f"{task}.any.{metric}.{node}_v1"
    spec = _describe(tmp_path, task, pipeline_id)
    result = _run(tmp_path, spec, [{"instance_id": "a", **ref}],
                  [{"instance_id": "a", "status": "ok", "prediction": {"text": prediction}}])
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["pipeline_id"] == pipeline_id
    assert report["score"] == score


@pytest.mark.parametrize("task,expected", [
    ("text_qa", "text_qa.any.exact_match.text_qa_v1"),
    ("text_classification", "text_classification.any.accuracy.text_classification_v1"),
    ("text_summarization", "text_summarization.any.rouge_l.text_summarization_v1"),
])
def test_default_routes_do_not_switch_to_longbench(task, expected):
    from sure_eval.evaluation.scripts.run import describe_pipeline

    assert describe_pipeline(task).pipeline_id == expected


@pytest.mark.parametrize("bad_refs", [
    [], [{"instance_id": "a", "answers": ["cat"]}] * 2,
    [{"instance_id": "a", "answers": []}],
    [{"instance_id": "a", "answers": ["cat"], "dataset": "triviaqa"}],
])
def test_invalid_reference_file_never_produces_a_report(tmp_path, bad_refs):
    spec = _describe(tmp_path, "text_qa", "text_qa.any.f1.longbench_qa_multifieldqa_en_v1")
    result = _run(tmp_path, spec, bad_refs,
                  [{"instance_id": "a", "status": "ok", "prediction": {"text": "cat"}}])
    assert result.exit_code != 0
    assert not (tmp_path / "out/report.json").exists()


def test_rouge_environment_reports_missing_optional_dependency(monkeypatch):
    from sure_eval.evaluation import env_check

    monkeypatch.setattr(env_check, "_import_available", lambda name: False)
    result = env_check.NodeEnvChecker().check_node("scoring/longbench_rouge_l")
    assert result.status == "failed"
    assert result.runtime == "pip_optional"
    assert result.details["missing_imports"] == ["rouge"]
    assert "rouge==1.0.1" in result.fix
