from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from sure_eval.cli import app
from sure_eval.evaluation.scripts import describe_pipeline, run_task
from sure_eval.evaluation.tasks.rir.pipeline import evaluate_rir_samples
from sure_eval.evaluation.tasks.rir.types import RIRSample


# v1 scores come from main at ede9fd1. Cases expose endpoint and
# normalization differences that disappear on identical RIR pairs.
CASES = (
    ("rir_npm", "tail", -200.0000000000, -6.9897000434),
    ("rt30_mae", "decay", 0.1500000000, 0.2999928609),
    ("rt60_mae", "decay", 0.2999927657, 0.2999928609),
    ("rir_drr_mae", "windows", 6.7264106561, 5.8087069226),
    ("rir_c50_mae", "windows", 3.0014095854, 6.7264106561),
    ("rir_c80_mae", "windows", 1.1809931208, 3.0014095854),
    ("rir_edc_mae", "floor", 1.2493873661, 0.0000000000),
    ("rir_iacc_full_mae", "lag", 0.8795617711, 0.8575679627),
    ("rir_iacc_early_mae", "early", 0.1587349265, 0.0000000000),
    ("rir_iacc_late_mae", "late", 0.8795617711, 0.8575679627),
    ("rir_itd_mae", "lag", 0.0000000000, 1.0000000000),
    ("rir_doa_mae", "lag", 0.0000000000, 30.0000000000),
)


def _fixed_pair(tmp_path: Path, case: str) -> RIRSample:
    rate = 1000
    if case == "tail":
        ref = np.array([1.0, 0, 0, 0])
        pred = np.array([1.0, 0, 0, 0, 0, 0.5])
    elif case == "windows":
        rate = 16000
        ref = np.zeros(1800)
        ref[[64, 1560]] = [1, 0.25]
        pred = ref.copy()
        pred[[24, 104, 864, 1344]] = [0.5, 0.25, 0.4, 0.3]
    elif case == "decay":
        t = np.arange(1000) / rate
        ref = np.power(10.0, -3 * t / 0.5)
        pred = np.power(10.0, -3 * t / 0.8)
    elif case == "floor":
        ref = np.zeros(10)
        ref[[0, 5]] = [1e-6, 1e-6]
        pred = ref * 2
    elif case == "lag":
        a = np.array([3, 2, -3, 3, -2, 2, 1, 2])
        b = np.array([3, 2, 2, -2, -3, 3, 1, -3])
        ref = np.column_stack([a, a])
        pred = np.column_stack([a, b])
    elif case == "early":
        a = np.zeros(80)
        a[[0, 5, 14, 50]] = [1, 0.3, -0.1, 0.2]
        b = np.roll(a, 1)
        b[0] = 0.7
        ref = np.column_stack([a, a])
        pred = np.column_stack([a, b])
    elif case == "late":
        a = np.array([3, 2, -3, 3, -2, 2, 1, 2])
        b = np.array([3, 2, 2, -2, -3, 3, 1, -3])
        ref = np.zeros((88, 2))
        ref[0] = 5
        ref[80:] = np.column_stack([a, a])
        pred = ref.copy()
        pred[80:, 1] = b
    else:
        raise ValueError(case)
    np.save(tmp_path / "pred.npy", pred)
    np.save(tmp_path / "ref.npy", ref)
    return RIRSample(
        str(tmp_path / "pred.npy"),
        str(tmp_path / "ref.npy"),
        sample_id=case,
        sample_rate=rate,
        metadata={"microphone_spacing_m": 0.686},
    )


@pytest.mark.parametrize("metric,case,old,new", CASES)
def test_historical_scores_and_opt_in_versions(tmp_path, metric, case, old, new):
    sample = _fixed_pair(tmp_path, case)
    base = f"rir.any.{metric}.{metric}"
    assert describe_pipeline("rir", metric=metric).pipeline_id == f"{base}_v1"
    for version, expected in (("v1", old), ("v2", new)):
        pid = f"{base}_{version}"
        out = tmp_path / version
        report = run_task("rir", samples=[sample], pipeline_id=pid, output_dir=str(out))
        description = json.loads((out / "pipeline_description.json").read_text())
        saved = json.loads((out / "report.json").read_text())
        assert report.metric == saved["metric"] == description["metric"] == metric
        assert saved["pipeline_id"] == description["pipeline_id"] == pid
        assert (
            saved["pipeline_trace"][0]["version"] == description["nodes"][0]["version"] == version
        )
        assert report.computation_node_ids == (f"scoring/{metric}",)
        assert saved["details"]["results"][metric]["score"] == pytest.approx(
            expected, rel=1e-9, abs=1e-9
        )


def test_old_iacc_configuration_still_selects_the_legacy_node(tmp_path):
    pid = "rir.any.rir_iacc_mae.rir_iacc_mae_v1"
    assert describe_pipeline("rir", metric="iacc").pipeline_id == pid
    result = run_task(
        "rir",
        samples=[_fixed_pair(tmp_path, "lag")],
        pipeline_id=pid,
        output_dir=str(tmp_path / "result"),
    )
    assert result.score == pytest.approx(0.8795617711)
    assert result.metric == "rir_iacc_mae"
    assert result.pipeline_id == pid


def test_rir_cli_preserves_mixed_bundle_versions(tmp_path):
    _fixed_pair(tmp_path, "decay")
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        json.dumps(
            dict(
                sample_id="decay",
                prediction_rir="pred.npy",
                reference_rir="ref.npy",
                sample_rate=1000,
            )
        )
        + "\n"
    )
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(app, [*args, "--json"])
        assert result.exit_code == 0, result.stdout
        return json.loads(result.stdout)

    listing = invoke("metric", "routes", "rir", "--metric", "rt30_mae")
    assert {r["pipeline_id"]: r["default"] for r in listing["routes"]} == {
        "rir.any.rt30_mae.rt30_mae_v1": True,
        "rir.any.rt30_mae.rt30_mae_v2": False,
    }
    pipeline = str(tmp_path / "pipeline.json")
    output = tmp_path / "bundle"
    invoke("metric", "describe", "rir", "--metrics", "rt30_mae/v2,rt60_mae", "--output", pipeline)
    assert invoke("env", "setup", "--pipeline", pipeline, "--dry-run")["actions"] == []
    invoke(
        "metric",
        "run",
        "--pipeline",
        pipeline,
        "--samples-jsonl",
        str(samples),
        "--output-dir",
        str(output),
        "--validate-env",
    )
    report = json.loads((output / "report.json").read_text())
    desc = json.loads((output / "pipeline_description.json").read_text())
    assert report["pipeline_kind"] == desc["pipeline_kind"] == "bundle"
    assert (
        report["pipeline_id"]
        == desc["pipeline_id"]
        == ("rir.any.multi.rt30_mae.rt30_mae_v2__rt60_mae.rt60_mae_v1")
    )
    assert (
        report["member_pipeline_ids"]
        == desc["member_pipeline_ids"]
        == ["rir.any.rt30_mae.rt30_mae_v2", "rir.any.rt60_mae.rt60_mae_v1"]
    )
    assert desc["execution_metrics"] == ["rt30_mae/v2", "rt60_mae"]
    assert [n["version"] for n in report["pipeline_trace"]] == ["v2", "v1"]
    assert [n["version"] for n in desc["nodes"]] == ["v2", "v1"]
    assert report["score"] == pytest.approx(0.2999928609, rel=1e-9)


def test_rir_disallows_two_versions_of_one_report_key(tmp_path):
    with pytest.raises(ValueError, match="one version"):
        describe_pipeline("rir", metrics=("rt30_mae", "rt30_mae/v2"))
    with pytest.raises(ValueError, match="one version"):
        evaluate_rir_samples([_fixed_pair(tmp_path, "decay")], metrics=("npm", "rir_npm/v2"))
    with pytest.raises(ValueError):
        describe_pipeline("rir", pipeline_id="rir.any.rir_ipd_mae.rir_ipd_mae_v2")


def test_v2_rt60_fallback_does_not_report_partial_t30(tmp_path):
    # A 30 dB decline from onset reaches -25 but never -35 dB.
    remaining = np.power(10.0, -3 * np.arange(501) / 500)
    rir = np.sqrt(-np.diff(remaining, append=0))
    path = tmp_path / "t20.npy"
    np.save(path, rir)
    sample = RIRSample(str(path), str(path), sample_id="t20", sample_rate=1000)
    report = evaluate_rir_samples([sample], metrics=("rt60_mae/v2",))
    row = report.details["results"]["rt60_mae"]["per_sample"][0]
    assert row["reference_rt60"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="RT30"):
        evaluate_rir_samples([sample], metrics=("rt30_mae/v2",))


@pytest.mark.parametrize("delay", (-10, 10))
def test_v2_npm_finds_lag_outside_shorter_file(tmp_path, delay):
    ref = np.array([0.0, 1.0, 0.0])
    pred = np.pad(ref, (abs(delay), 0))
    if delay < 0:
        ref, pred = pred, ref
    np.save(tmp_path / "ref.npy", ref)
    np.save(tmp_path / "pred.npy", pred)
    sample = RIRSample(str(tmp_path / "pred.npy"), str(tmp_path / "ref.npy"), sample_rate=16000)
    report = evaluate_rir_samples([sample], metrics=("rir_npm/v2",))
    assert report.details["results"]["rir_npm"]["per_sample"][0]["best_lag_samples"] == delay
    assert report.score < -100
