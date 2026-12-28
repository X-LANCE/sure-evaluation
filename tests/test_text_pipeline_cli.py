"""Route discovery, exact identity, reference alignment and per-item scores."""
import json

import pytest
from typer.testing import CliRunner

from sure_eval.cli import app


@pytest.mark.parametrize(("task", "metric", "ref", "answer", "expected"), [
    ("text_generation", "numeric_exact_match", {"answer": "1200"}, "#### 1,200", 1),
    ("text_generation", "multiple_choice_accuracy", {"answer": "B", "choices": "ABCD"}, "A", 0),
    ("text_generation", "paragraph_retrieval", {"answers": ["Paragraph 2"]}, "2 or 5", 0.5),
    ("text_generation", "ifeval_strict", {"key": 1, "prompt": "Avoid commas.",
     "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}, "hello", 1),
    ("text_classification", "accuracy", {"label": "News"}, "label: NEWS", 1),
    ("text_qa", "exact_match", {"answers": ["pig", "🐖"]}, "PIG!", 1),
    ("text_summarization", "rouge_l", {"summary": "one two"}, "one three", 0.5),
])
def test_text_route_cli(tmp_path, task, metric, ref, answer, expected):
    cli = CliRunner()

    def invoke(args):
        result = cli.invoke(app, args)
        assert result.exit_code == 0, (result.output, result.exception)
        return result.output

    inventory = json.loads(invoke(["metric", "routes", task, "--metric", metric, "--json"]))
    # Multiple benchmark profiles may share a metric; keep testing the original
    # SURE route rather than relying on there being only one listed pipeline.
    node = {"text_classification": "text_classification", "text_qa": "text_qa",
            "text_summarization": "text_summarization"}.get(task, metric)
    original_id = f"{task}.any.{metric}.{node}_v1"
    route, = [route for route in inventory["routes"] if route["pipeline_id"] == original_id]
    pipeline = tmp_path / "pipeline.json"
    invoke(["metric", "describe", task, "--pipeline-id", route["pipeline_id"],
            "--output", str(pipeline)])
    if metric == "ifeval_strict":
        pytest.importorskip("instruction_following_eval.evaluation_lib")
    refs, hyps = tmp_path / "ref.jsonl", tmp_path / "hyp.jsonl"
    refs.write_text(json.dumps({"instance_id": "sample", **ref}) + "\n", encoding="utf-8")
    hyps.write_text(json.dumps({"instance_id": "sample", "status": "ok",
                                "prediction": {"text": answer}}) + "\n", encoding="utf-8")
    invoke(["metric", "run", "--pipeline", str(pipeline), "--ref-file", str(refs),
            "--hyp-file", str(hyps), "--output-dir", str(tmp_path), "--json"])
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["pipeline_id"] == route["pipeline_id"]
    assert report["score"] == expected
    assert report["details"]["items"][0]["instance_id"] == "sample"


def _numeric_refs(count):
    return "\n".join(
        json.dumps({"instance_id": f"s{i}", "answer": str(1200 + i)})
        for i in range(count)
    ) + "\n"


def test_numeric_profile_gate_blocks_incomplete_profile(tmp_path):
    cli = CliRunner()
    inventory = json.loads(
        cli.invoke(app, ["metric", "routes", "text_generation",
                         "--metric", "numeric_exact_match", "--json"]).output
    )
    route, = inventory["routes"]
    pipeline = tmp_path / "pipeline.json"
    cli.invoke(app, ["metric", "describe", "text_generation",
                     "--pipeline-id", route["pipeline_id"], "--output", str(pipeline)])
    refs, hyps = tmp_path / "ref.jsonl", tmp_path / "hyp.jsonl"
    refs.write_text(_numeric_refs(10), encoding="utf-8")
    hyps.write_text(
        "\n".join(
            json.dumps({"instance_id": f"s{i}", "status": "ok", "prediction": {"text": "1200"}})
            for i in range(10)
        ) + "\n",
        encoding="utf-8",
    )
    result = cli.invoke(app, ["metric", "run", "--pipeline", str(pipeline),
                              "--ref-file", str(refs), "--hyp-file", str(hyps),
                              "--output-dir", str(tmp_path), "--json",
                              "--require-complete-profile"])
    assert result.exit_code == 1
    assert "Incomplete numeric_exact_match profile" in result.output


def test_numeric_profile_gate_reports_incomplete_without_flag(tmp_path):
    cli = CliRunner()
    inventory = json.loads(
        cli.invoke(app, ["metric", "routes", "text_generation",
                         "--metric", "numeric_exact_match", "--json"]).output
    )
    route, = inventory["routes"]
    pipeline = tmp_path / "pipeline.json"
    cli.invoke(app, ["metric", "describe", "text_generation",
                     "--pipeline-id", route["pipeline_id"], "--output", str(pipeline)])
    refs, hyps = tmp_path / "ref.jsonl", tmp_path / "hyp.jsonl"
    refs.write_text(_numeric_refs(10), encoding="utf-8")
    hyps.write_text(
        "\n".join(
            json.dumps({"instance_id": f"s{i}", "status": "ok", "prediction": {"text": "1200"}})
            for i in range(10)
        ) + "\n",
        encoding="utf-8",
    )
    result = cli.invoke(app, ["metric", "run", "--pipeline", str(pipeline),
                              "--ref-file", str(refs), "--hyp-file", str(hyps),
                              "--output-dir", str(tmp_path), "--json"])
    assert result.exit_code == 0, (result.output, result.exception)
    summary = json.loads(result.output)
    assert summary["profile_complete"] is False
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["details"]["profile_validation"]["complete"] is False


def test_non_numeric_profile_gate_is_noop(tmp_path):
    cli = CliRunner()
    inventory = json.loads(
        cli.invoke(app, ["metric", "routes", "text_qa", "--metric", "exact_match", "--json"]).output
    )
    route, = inventory["routes"]
    pipeline = tmp_path / "pipeline.json"
    cli.invoke(app, ["metric", "describe", "text_qa",
                     "--pipeline-id", route["pipeline_id"], "--output", str(pipeline)])
    refs, hyps = tmp_path / "ref.jsonl", tmp_path / "hyp.jsonl"
    refs.write_text(json.dumps({"instance_id": "s0", "answers": ["pig"]}) + "\n", encoding="utf-8")
    hyps.write_text(json.dumps({"instance_id": "s0", "status": "ok",
                                "prediction": {"text": "pig"}}) + "\n", encoding="utf-8")
    result = cli.invoke(app, ["metric", "run", "--pipeline", str(pipeline),
                              "--ref-file", str(refs), "--hyp-file", str(hyps),
                              "--output-dir", str(tmp_path), "--json",
                              "--require-complete-profile"])
    assert result.exit_code == 0, (result.output, result.exception)
    summary = json.loads(result.output)
    assert summary["profile_complete"] is True
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["details"]["profile_validation"]["note"] == "no pinned profile for this metric"
