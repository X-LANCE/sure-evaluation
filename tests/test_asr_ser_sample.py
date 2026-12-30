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


def test_legacy_v1_rejects_ambiguous_chinese_key_without_writer(tmp_path: Path) -> None:
    import pytest

    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("样本一\t你好\n样本二\t世界\n", encoding="utf-8")
    hyp.write_text("样本一\t你好\n样本二\t世界\n", encoding="utf-8")
    from sure_eval.evaluation.nodes.scoring.wenet_wer.node import score_wenet_cer
    from sure_eval.evaluation.nodes.scoring.wenet_wer.wenet_compute_cer import compute_wer

    with pytest.raises(ValueError, match="ASR_KEY_ALIGNMENT_UNSAFE"):
        score_wenet_cer(
            __import__("sure_eval.evaluation.core.types", fromlist=["KeyTextFiles"]).KeyTextFiles(
                ref_file=str(ref), hyp_file=str(hyp)
            )
        )
    with pytest.raises(ValueError, match="ASR_KEY_ALIGNMENT_UNSAFE"):
        compute_wer(str(ref), str(hyp), tochar=True)


def test_v1_collision_is_rejected(tmp_path: Path) -> None:
    import pytest

    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("样\t你好\n", encoding="utf-8")
    hyp.write_text("样\t你好\n样本\t世界\n", encoding="utf-8")
    from sure_eval.evaluation.nodes.scoring.wenet_wer.wenet_compute_cer import compute_wer

    with pytest.raises(ValueError, match="ASR_KEY_ALIGNMENT_UNSAFE"):
        compute_wer(str(ref), str(hyp), tochar=True)


def test_failed_publish_restores_previous_complete_result(tmp_path: Path) -> None:
    import pytest

    pipeline_id = "asr.en.wer.whisper_norm_english_v1.wenet_wer_v1"
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("a\thello\n", encoding="utf-8")
    hyp.write_text("a\thello\n", encoding="utf-8")
    out = tmp_path / "out"
    _run(tmp_path, pipeline_id, "a\thello\n", "a\thello\n")
    # _run uses tmp_path/out; verify baseline
    old = {name: (out / name).read_bytes() for name in ("report.json", "pipeline_description.json", "sample_scores.jsonl", "asr_outputs.json")}
    (out / "sample_scores.jsonl").unlink()
    (out / "sample_scores.jsonl").mkdir()
    hyp.write_text("a\twrong\n", encoding="utf-8")
    with pytest.raises(OSError):
        _run(tmp_path, pipeline_id, "a\thello\n", "a\twrong\n")
    for name in ("report.json", "pipeline_description.json", "asr_outputs.json"):
        assert (out / name).read_bytes() == old[name]
    assert (out / "sample_scores.jsonl").is_dir()


def test_concurrent_publish_summaries_keep_transaction_snapshots(tmp_path: Path) -> None:
    pipeline_id = "asr.en.wer.whisper_norm_english_v1.wenet_wer_v1"
    out = tmp_path / "out"
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("a\thello\nb\tworld\n", encoding="utf-8")
    hyp.write_text("a\thello\nb\tworld\n", encoding="utf-8")
    first = _run(tmp_path, pipeline_id, "a\thello\nb\tworld\n", "a\thello\nb\tworld\n")
    first_publish = first.details["asr_publish"]
    # Second call to the same output directory must not mutate first's snapshot.
    (tmp_path / "ref.txt").write_text("a\thello\n", encoding="utf-8")
    (tmp_path / "hyp.txt").write_text("a\twrong\n", encoding="utf-8")
    from sure_eval.evaluation.scripts.asr import run
    second = run(
        ref_file=str(tmp_path / "ref.txt"),
        hyp_file=str(tmp_path / "hyp.txt"),
        output_dir=str(out),
        pipeline_id=pipeline_id,
    )
    second_publish = second.details["asr_publish"]
    assert first_publish["transaction_id"] != second_publish["transaction_id"]
    assert first_publish["files"]["sample_scores.jsonl"]["sha256"] != second_publish["files"]["sample_scores.jsonl"]["sha256"]
    first_sample = Path(first_publish["sample_scores_path"]).read_text(encoding="utf-8")
    second_sample = Path(second_publish["sample_scores_path"]).read_text(encoding="utf-8")
    assert "world" in first_sample
    assert "world" not in second_sample


def test_keyboard_interrupt_before_sample_replace_restores_old_files(tmp_path: Path, monkeypatch) -> None:
    from pathlib import Path as _Path
    from unittest import mock

    pipeline_id = "asr.en.wer.whisper_norm_english_v1.wenet_wer_v1"
    out = tmp_path / "out"
    _run(tmp_path, pipeline_id, "a\thello\n", "a\thello\n")
    old = {name: (out / name).read_bytes() for name in ("report.json", "pipeline_description.json", "sample_scores.jsonl", "asr_outputs.json")}
    original = _Path.replace

    def interrupted(self, target):
        if self.name == "sample_scores.jsonl" and _Path(target).name == "sample_scores.jsonl":
            raise KeyboardInterrupt()
        return original(self, target)

    (tmp_path / "hyp.txt").write_text("a\twrong\n", encoding="utf-8")
    with mock.patch.object(_Path, "replace", new=interrupted):
        try:
            _run(tmp_path, pipeline_id, "a\thello\n", "a\twrong\n")
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("expected KeyboardInterrupt")
    for name, content in old.items():
        assert (out / name).read_bytes() == content


def test_no_tab_prediction_is_rejected_with_path_and_line(tmp_path: Path) -> None:
    import pytest

    pipeline_id = "asr.en.wer.whisper_norm_english_v1.wenet_wer_v1"
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("a\thello\nb\tworld\n", encoding="utf-8")
    hyp.write_text("a\thello\nb malformed\n", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        _run(tmp_path, pipeline_id, ref.read_text(), hyp.read_text())
    assert "hyp.txt:2" in str(excinfo.value)


def test_legacy_v1_rejects_nonempty_key_without_parsed_id(tmp_path: Path) -> None:
    import pytest

    from sure_eval.evaluation.nodes.scoring.wenet_wer.wenet_compute_cer import compute_wer

    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("a\t你好\n!\t\n", encoding="utf-8")
    hyp.write_text("a\t你们\n!\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ASR_KEY_ALIGNMENT_UNSAFE"):
        compute_wer(str(ref), str(hyp), tochar=True)


def test_v2_key_with_empty_body_counts_as_sentence(tmp_path: Path) -> None:
    from sure_eval.evaluation.core.edit_statistics import AsrStatisticsAccumulator
    from sure_eval.evaluation.nodes.scoring.wenet_wer.wenet_compute_cer import compute_wer

    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("a\t你好\n!\t\n", encoding="utf-8")
    hyp.write_text("a\t你们\n!\t\n", encoding="utf-8")
    acc = AsrStatisticsAccumulator()
    result = compute_wer(str(ref), str(hyp), tochar=True, key_mode="v2", statistics=acc)
    assert result["all"] == 2
    assert acc.num_sentences == 2
    assert acc.sentence_errors == 1
    assert acc.result_fields()["ser"] == 0.5


def test_recovery_does_not_rollback_completed_transaction(tmp_path: Path) -> None:
    from sure_eval.evaluation.scripts.asr import _recover_pending_transactions, run

    pipeline_id = "asr.en.wer.whisper_norm_english_v1.wenet_wer_v1"
    out = tmp_path / "out"
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("a\thello\n", encoding="utf-8")
    hyp.write_text("a\thello\n", encoding="utf-8")
    run(ref_file=str(ref), hyp_file=str(hyp), output_dir=str(out), pipeline_id=pipeline_id)
    manifest = json.loads((out / "asr_outputs.json").read_text(encoding="utf-8"))
    tx = manifest["transaction_id"]
    tx_dir = out / ".asr_transactions" / tx
    data = json.loads((tx_dir / "transaction.json").read_text(encoding="utf-8"))
    data["state"] = "prepared"
    (tx_dir / "transaction.json").write_text(json.dumps(data), encoding="utf-8")
    old = {name: (out / name).read_bytes() for name in ("report.json", "sample_scores.jsonl")}
    _recover_pending_transactions(out)
    for name, content in old.items():
        assert (out / name).read_bytes() == content
    assert json.loads((tx_dir / "transaction.json").read_text(encoding="utf-8"))["state"] == "completed"
