from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sure_eval.cli import app
from sure_eval.evaluation.agent_plan import build_agent_plan
from sure_eval.evaluation.scripts import describe_pipeline, run_task
from sure_eval.evaluation.tasks.add import evaluate_add_files

PIPELINE_ID = "add.any.eer.det_eer_v1"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "readme"
REFERENCE = EXAMPLES / "add_reference.jsonl"
PREDICTIONS = EXAMPLES / "add_scores.jsonl"


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ((0.1, 0.2, 0.8, 0.9), 0),
        ((0.5,) * 4, 50),
        ((0.8, 0.9, 0.1, 0.2), 100),
    ],
)
def test_add_eer_orderings(tmp_path, scores, expected):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "".join(
            json.dumps({"key": key, "score": score}) + "\n"
            for key, score in zip("abcd", scores)
        ),
        encoding="utf-8",
    )
    assert evaluate_add_files(str(REFERENCE), str(predictions)).score == pytest.approx(expected)


def test_add_eer_interpolates_an_unequal_class_crossing(tmp_path):
    reference = tmp_path / "reference.jsonl"
    prediction = tmp_path / "prediction.jsonl"
    rows = [
        ("a", "bonafide", 0.2),
        ("b", "bonafide", 0.7),
        ("c", "bonafide", 0.8),
        ("d", "spoof", 0.4),
        ("e", "spoof", 0.9),
    ]
    reference.write_text(
        "".join(json.dumps({"key": key, "label": label}) + "\n" for key, label, _ in rows),
        encoding="utf-8",
    )
    prediction.write_text(
        "".join(json.dumps({"key": key, "score": score}) + "\n" for key, _, score in rows),
        encoding="utf-8",
    )

    report = evaluate_add_files(str(reference), str(prediction))
    # Miss rate is 1/2 while false alarms cross from 1/3 to 2/3.
    assert report.score == pytest.approx(50)
    assert report.details["results"]["eer"]["threshold"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("role", "data", "message"),
    [
        ("reference", '{"key":"a","label":"unknown"}', "label must be"),
        ("reference", '{"key":"a","label":"bonafide"}', "both bonafide and spoof"),
        ("reference", "broken", "invalid JSON"),
        ("prediction", '{"key":"a","score":NaN}', "finite JSON number"),
        ("prediction", '{"key":"a","score":true}', "finite JSON number"),
        ("prediction", '{"key":"a","score":0}\n{"key":"a","score":1}', "duplicate ADD key"),
        ("prediction", '{"key":"e","score":0}', "unexpected predictions"),
        ("prediction", "", "at least one ADD row"),
    ],
)
def test_add_rejects_invalid_inputs(tmp_path, role, data, message):
    changed = tmp_path / "changed.jsonl"
    changed.write_text(data, encoding="utf-8")
    reference = changed if role == "reference" else REFERENCE
    predictions = changed if role == "prediction" else PREDICTIONS
    if message == "both bonafide and spoof":
        predictions = tmp_path / "one_prediction.jsonl"
        predictions.write_text('{"key":"a","score":0.1}', encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        evaluate_add_files(str(reference), str(predictions))


def test_add_script_and_agent(tmp_path):
    assert describe_pipeline("add", metric="eer").pipeline_id == PIPELINE_ID
    report = run_task(
        "add", reference_jsonl=str(REFERENCE), sample_output=str(PREDICTIONS),
        output_dir=str(tmp_path), pipeline_id=PIPELINE_ID,
    )
    assert report.score == pytest.approx(50)
    assert report.details["results"]["eer"]["threshold"] == pytest.approx(0.8)
    agent_route = build_agent_plan("add", metric="eer", include_root_env=False)["selected_routes"][0]
    assert agent_route["pipeline_id"] == PIPELINE_ID
    assert agent_route["setup_required"] is False


def test_add_cli_end_to_end(tmp_path):
    runner = CliRunner()
    routes = runner.invoke(app, ["metric", "routes", "add", "--metric", "eer", "--json"])
    assert routes.exit_code == 0, routes.output
    assert json.loads(routes.output)["routes"][0]["pipeline_id"] == PIPELINE_ID

    pipeline = tmp_path / "pipeline.json"
    described = runner.invoke(
        app, ["metric", "describe", "add", "--pipeline-id", PIPELINE_ID, "--output", str(pipeline)]
    )
    assert described.exit_code == 0, described.output
    output = tmp_path / "out"
    args = [
        "metric", "run", "--pipeline", str(pipeline),
        "--reference-jsonl", str(REFERENCE), "--output-dir", str(output), "--json",
    ]
    missing = runner.invoke(app, args)
    assert missing.exit_code != 0
    assert "sample_output" in missing.output

    scored = runner.invoke(app, [*args, "--sample-output", str(PREDICTIONS)])
    assert scored.exit_code == 0, scored.output
    assert json.loads(scored.output)["score"] == pytest.approx(50)
    for artifact in ("report.json", "pipeline_description.json"):
        payload = json.loads((output / artifact).read_text(encoding="utf-8"))
        assert payload["pipeline_id"] == PIPELINE_ID
        assert payload["computation_node_ids"] == ["scoring/det_eer"]
