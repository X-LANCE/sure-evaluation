import json

from sure_eval.evaluation.tasks.mmbench.pipeline import evaluate_mmbench_files
from sure_eval.evaluation.tasks.mmmu.pipeline import evaluate_mmmu_files


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _mc_sample(sample_id, answer, *, category="logic", subject="Accounting", qtype="multiple-choice", image_path):
    return {
        "sample_id": sample_id,
        "dataset": "MMBench" if sample_id.startswith("mmb") else "MMMU",
        "split": "dev" if sample_id.startswith("mmb") else "validation",
        "question": "Choose one",
        "images": [{"path": str(image_path)}],
        "choices": ["first", "second"],
        "answer": answer,
        "task_type": "multiple_choice",
        "metadata": {
            "category": category,
            "base_id": 1,
            "round_id": 0,
            "subject": subject,
            "question_type": qtype,
        },
    }


def test_mmbench_circular_excludes_incomplete_groups(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    groups = tmp_path / "groups.jsonl"
    _write(
        samples,
        [
            _mc_sample("mmb-1-r0", "A", image_path=image),
            _mc_sample("mmb-1-r1", "B", image_path=image),
            _mc_sample("mmb-2-r0", "A", image_path=image),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "mmb-1-r0", "response": "A"},
            {"sample_id": "mmb-1-r1", "response": "B"},
            {"sample_id": "mmb-2-r0", "response": "B"},
        ],
    )
    _write(
        groups,
        [
            {
                "group_id": "mmb-1",
                "sample_ids": ["mmb-1-r0", "mmb-1-r1"],
                "round_count": 2,
                "expected_round_count": 2,
                "complete": True,
            },
            {
                "group_id": "mmb-2",
                "sample_ids": ["mmb-2-r0"],
                "round_count": 1,
                "expected_round_count": 2,
                "complete": False,
            },
        ],
    )

    report = evaluate_mmbench_files(
        samples_jsonl=str(samples),
        predictions_jsonl=str(predictions),
        groups_jsonl=str(groups),
    )

    assert report.score == 1.0
    assert report.details["scoring_result"]["round_accuracy"] == 2 / 3
    assert report.details["scoring_result"]["incomplete_group_ids"] == ["mmb-2"]
    assert report.pipeline_id == "mmbench.any.circular_accuracy.mmbench_circular_v1"


def test_mmmu_pipeline_reports_subject_and_question_type_scores(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    rows = [
        _mc_sample("mmmu-a", "A", subject="Accounting", image_path=image),
        _mc_sample("mmmu-b", "B", subject="Biology", qtype="open", image_path=image),
    ]
    rows[1]["task_type"] = "free_form"
    rows[1].pop("choices")
    rows[1]["answer"] = "mitosis"
    _write(samples, rows)
    _write(
        predictions,
        [
            {"sample_id": "mmmu-a", "response": "A"},
            {"sample_id": "mmmu-b", "response": "wrong"},
        ],
    )

    report = evaluate_mmmu_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )

    assert report.score == 0.5
    assert report.details["scoring_result"]["subject_scores"]["Accounting"]["accuracy"] == 1.0
    assert report.details["scoring_result"]["subject_scores"]["Biology"]["accuracy"] == 0.0
    assert report.pipeline_id == "mmmu.any.accuracy.mmmu_accuracy_v1"
