from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from sure_eval.cli import app
from sure_eval.evaluation.agent_plan import build_agent_plan
from sure_eval.evaluation.nodes.scoring.add_min_dcf.node import score_min_dcf
from sure_eval.evaluation.nodes.scoring.det_rate.node import score_det_rate
from sure_eval.evaluation.scripts import describe_pipeline, run_task
from sure_eval.evaluation.tasks.add import evaluate_add_files

PIPELINE_ID = "add.any.eer.det_eer_v1"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "readme"
REFERENCE = EXAMPLES / "add_reference.jsonl"
PREDICTIONS = EXAMPLES / "add_scores.jsonl"
MIN_DCF_PIPELINE_ID = "add.any.min_dcf.add_min_dcf_v1"
EXAMPLE_DCF = {"p_bonafide": 0.8, "c_frr": 1.0, "c_far": 1.0, "normalize": True}


def test_add_asvspoof2019_tdcf_cli(tmp_path):
    runner = CliRunner()
    pipeline = tmp_path / "pipeline.json"
    output = tmp_path / "out"
    metric = "min_tdcf_asvspoof2019_la"
    result = runner.invoke(
        app, ["metric", "describe", "add", "--metric", metric, "--output", str(pipeline)],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(pipeline.read_text(encoding="utf-8"))["required_roles"] == [
        "reference_jsonl", "sample_output", "asv_scores",
    ]
    args = [
        "metric", "run", "--pipeline", str(pipeline), "--reference-jsonl", str(REFERENCE),
        "--sample-output", str(PREDICTIONS), "--output-dir", str(output), "--json",
    ]
    missing = runner.invoke(app, args)
    assert missing.exit_code != 0 and "asv_scores" in missing.output

    asv_scores = tmp_path / "asv.txt"
    asv_scores.write_text(
        "bonafide target 1\nbonafide target 3\nbonafide nontarget 0\n"
        "bonafide nontarget 2\nA01 spoof 0.5\nA02 spoof 2.5\n",
        encoding="utf-8",
    )
    scored = runner.invoke(app, [*args, "--asv-scores", str(asv_scores)])
    assert scored.exit_code == 0, scored.output
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["pipeline_id"] == f"add.any.{metric}.tdcf_asvspoof2019_v1"
    assert report["input_files"]["asv_scores"] == str(asv_scores)
    result = report["details"]["results"][metric]
    assert result["asv"]["threshold"] == 1.0
    assert result["asv"]["p_miss"] == 0.0
    assert result["asv"]["p_fa"] == result["asv"]["p_miss_spoof"] == 0.5
    assert result["c1"] == pytest.approx(0.893)
    assert result["c2"] == result["normalization_factor"] == 0.25
    assert report["score"] == 0.5
    assert (result["far_percent"], result["frr_percent"], result["threshold"]) == (50, 0, 0.9)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("bonafide target NaN\n", "ASV score must be finite"),
        ("bonafide bonafide 0.5\n", "expected ASV source, class and score"),
        ("bonafide target 0.5\n", "requires target, nontarget and spoof"),
        ("bonafide target 1\nbonafide nontarget 0\nA01 spoof -1\n", "positive C1 and C2"),
    ],
)
def test_add_asvspoof2019_tdcf_rejects_invalid_asv(tmp_path, content, message):
    asv_scores = tmp_path / "asv.txt"
    asv_scores.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        evaluate_add_files(
            str(REFERENCE), str(PREDICTIONS),
            metric="min_tdcf_asvspoof2019_la", asv_scores=str(asv_scores),
        )


def test_add_min_dcf_cli(tmp_path):
    runner = CliRunner()
    pipeline = tmp_path / "pipeline.json"
    described = runner.invoke(
        app, ["metric", "describe", "add", "--pipeline-id", MIN_DCF_PIPELINE_ID,
              "--output", str(pipeline)]
    )
    assert described.exit_code == 0, described.output
    spec = json.loads(pipeline.read_text(encoding="utf-8"))
    assert spec["run_args"]["min_dcf"] == dict.fromkeys(EXAMPLE_DCF)
    output = tmp_path / "result"
    args = [
        "metric", "run", "--pipeline", str(pipeline), "--reference-jsonl", str(REFERENCE),
        "--sample-output", str(PREDICTIONS), "--output-dir", str(output), "--json",
    ]
    missing = runner.invoke(app, args)
    assert missing.exit_code != 0
    assert "p_bonafide" in missing.output

    spec["run_args"]["min_dcf"] = EXAMPLE_DCF
    pipeline.write_text(json.dumps(spec), encoding="utf-8")
    scored = runner.invoke(app, args)
    assert scored.exit_code == 0, scored.output
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["pipeline_id"] == MIN_DCF_PIPELINE_ID
    assert report["score"] == pytest.approx(0.5)
    result = report["details"]["results"]["min_dcf"]
    assert result["raw_min_dcf"] == pytest.approx(0.1)
    assert result["normalization_factor"] == pytest.approx(0.2)
    assert (result["far_percent"], result["frr_percent"]) == (50.0, 0.0)
    assert result["threshold"] == 0.9


@pytest.mark.parametrize(
    ("prior", "far", "frr", "threshold", "decision_rule"),
    [
        (0.75, 100.0, 0.0, None, "accept_all"),
        (0.25, 0.0, 100.0, 0.5, "reject_if_score_gte_threshold"),
        (0.5, 100.0, 0.0, None, "accept_all"),
    ],
)
def test_add_min_dcf_ties_and_endpoints(prior, far, frr, threshold, decision_rule):
    result = score_min_dcf(
        np.array([0.5, 0.5]), np.array([0, 1]),
        p_bonafide=prior, c_frr=1.0, c_far=1.0, normalize=False,
    ).details["result"]
    assert result["score"] == min(prior, 1 - prior)
    assert result["normalization_factor"] == 1.0
    assert (result["far_percent"], result["frr_percent"]) == (far, frr)
    assert result["threshold"] == threshold
    assert result["decision_rule"] == decision_rule


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("p_bonafide", 0), ("p_bonafide", 1), ("p_bonafide", float("nan")),
        ("c_frr", -1), ("c_frr", True), ("c_frr", 10**400),
        ("c_far", 0), ("c_far", float("inf")), ("c_far", "1"),
        ("normalize", 1),
    ],
)
def test_add_min_dcf_rejects_invalid_parameters(key, value):
    with pytest.raises(ValueError, match=key):
        evaluate_add_files(
            str(REFERENCE), str(PREDICTIONS),
            metric="min_dcf", min_dcf={**EXAMPLE_DCF, key: value},
        )


@pytest.mark.parametrize(
    ("metric", "expected_far", "expected_frr", "threshold"),
    [
        ("far_at_frr_1pct", 50.0, 0.0, 0.9),
        ("frr_at_far_1pct", 0.0, 50.0, 0.4),
    ],
)
def test_add_operating_point_cli(tmp_path, metric, expected_far, expected_frr, threshold):
    runner = CliRunner()
    pipeline_id = f"add.any.{metric}.det_rate_v1"
    pipeline = tmp_path / "pipeline.json"
    output = tmp_path / "result"
    routes = runner.invoke(app, ["metric", "routes", "add", "--json"])
    assert routes.exit_code == 0, routes.output
    assert json.loads(routes.output)["default_pipeline_id"] == PIPELINE_ID
    described = runner.invoke(
        app, ["metric", "describe", "add", "--pipeline-id", pipeline_id, "--output", str(pipeline)]
    )
    assert described.exit_code == 0, described.output
    result = runner.invoke(
        app,
        [
            "metric", "run", "--pipeline", str(pipeline), "--reference-jsonl", str(REFERENCE),
            "--sample-output", str(PREDICTIONS), "--output-dir", str(output), "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    description = json.loads((output / "pipeline_description.json").read_text(encoding="utf-8"))
    assert report["pipeline_id"] == description["pipeline_id"] == pipeline_id
    scored = report["details"]["results"][metric]
    assert scored["score"] == 50.0
    assert scored["far_percent"] == expected_far
    assert scored["frr_percent"] == expected_frr
    assert scored["threshold"] == pytest.approx(threshold)


def test_add_operating_points_keep_tied_scores_together():
    labels = np.array([0, 1], dtype=np.uint8)
    scores = np.array([0.5, 0.5])
    far = score_det_rate(scores, labels, metric="far_at_frr_1pct").details["result"]
    frr = score_det_rate(scores, labels, metric="frr_at_far_1pct").details["result"]
    assert (far["far_percent"], far["frr_percent"]) == (100.0, 0.0)
    assert far["threshold"] is None
    assert far["decision_rule"] == "accept_all"
    assert (frr["far_percent"], frr["frr_percent"]) == (0.0, 100.0)


@pytest.mark.parametrize("metric", ["far_at_frr_1pct", "frr_at_far_1pct"])
def test_add_operating_point_allows_exactly_one_percent(metric):
    labels = np.repeat(np.array([0, 1], dtype=np.uint8), 100)
    scores = np.array([0.1] * 99 + [0.6] + [0.4] + [0.9] * 99)
    result = score_det_rate(scores, labels, metric=metric).details["result"]
    assert result["score"] == 0.0
    constrained = "frr" if metric == "far_at_frr_1pct" else "far"
    assert result[f"{constrained}_percent"] == 1.0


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
