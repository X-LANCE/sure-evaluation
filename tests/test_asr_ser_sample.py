from __future__ import annotations

import json
from pathlib import Path

from sure_eval.evaluation.core.types import EvaluationReport
from sure_eval.evaluation.scripts.asr import run


def _run(tmp_path: Path, pipeline_id: str, ref: str, hyp: str) -> EvaluationReport:
    ref_file = tmp_path / "ref.txt"
    hyp_file = tmp_path / "hyp.txt"
    ref_file.write_text(ref, encoding="utf-8")
    hyp_file.write_text(hyp, encoding="utf-8")
    report = run(
        ref_file=str(ref_file),
        hyp_file=str(hyp_file),
        pipeline_id=pipeline_id,
        output_dir=str(tmp_path / "out"),
    )
    return report


def test_g1_ser_and_sample_rows(tmp_path: Path) -> None:
    pipeline_id = "asr.en.wer.whisper_norm_english_v1.wenet_wer_v1"
    report = _run(
        tmp_path,
        pipeline_id,
        "a\thello world\nb\tred blue green\nc\t\nd\tbye\ne\t\n",
        "a\thello world\nb\tred sky green\nc\thello\nd\t\ne\t\n",
    )
    assert report.score == 0.5
    ser = report.details["derived_metrics"]["ser"]
    assert ser["score"] == 0.6
    assert ser["sentence_errors"] == 3
    assert ser["num_sentences"] == 5
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "sample_scores.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["ref_index"] for row in rows] == [0, 1, 2, 3, 4]
    assert [row["sentence_error"] for row in rows] == [False, True, True, True, False]
    assert rows[2]["score"] is None
    assert rows[2]["details"]["ins"] == 1
    assert sum(row["details"]["all"] for row in rows) == 6
    assert sum(row["details"]["sub"] for row in rows) == 1
    assert sum(row["details"]["del"] for row in rows) == 1
    assert sum(row["details"]["ins"] for row in rows) == 1
    manifest = json.loads((tmp_path / "out" / "asr_outputs.json").read_text(encoding="utf-8"))
    assert manifest["sample_scores_status"] == "written"
    assert "sample_scores.jsonl" in manifest["files"]


def test_key_safe_v2_route(tmp_path: Path) -> None:
    pipeline_id = "asr.zh.cer.aispeech_norm_zh_v1.wenet_cer_v2"
    report = _run(
        tmp_path,
        pipeline_id,
        "样本一\t你好\n样本二\t世界\n",
        "样本一\t你好\n样本二\t世界\n",
    )
    assert report.score == 0.0
    assert report.details["derived_metrics"]["ser"]["score"] == 0.0
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "sample_scores.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["key"] for row in rows] == ["样本一", "样本二"]
