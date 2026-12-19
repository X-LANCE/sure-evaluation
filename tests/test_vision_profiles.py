import pytest

from sure_eval.evaluation.tasks.mathvista.pipeline import evaluate_mathvista_files
from sure_eval.evaluation.tasks.mme.pipeline import evaluate_mme_files
from sure_eval.evaluation.vision_profiles import validate_vision_profile
from sure_eval.evaluation.vision_samples import VisionSample


def _sample(sample_id: str, dataset: str, split: str, *, metadata=None, task_type="free_form", answer="x", choices=()):
    return VisionSample(
        sample_id=sample_id,
        dataset=dataset,
        split=split,
        question="question",
        images=(),
        task_type=task_type,
        choices=tuple(choices),
        answer=answer,
        metadata=metadata or {},
    )


def test_profile_validation_reports_incomplete_and_complete_profiles(tmp_path) -> None:
    partial = validate_vision_profile(
        "mathvista",
        [_sample("one", "MathVista", "testmini")],
    )
    assert partial["complete"] is False
    assert any("sample count mismatch" in issue for issue in partial["issues"])

    full = validate_vision_profile(
        "mathvista",
        [_sample(f"s{i}", "MathVista", "testmini") for i in range(1000)],
    )
    assert full["complete"] is True
    assert full["actual"]["total"] == 1000


def test_vision_pipeline_strict_profile_mode(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    import json

    rows = [
        {
            "sample_id": "math-1",
            "dataset": "MathVista",
            "split": "testmini",
            "question": "What is 2 + 2?",
            "images": [{"path": str(image)}],
            "answer": "4",
            "task_type": "numeric",
            "metadata": {"answer_type": "integer", "question_type": "free_form"},
        }
    ]
    samples.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    predictions.write_text(
        json.dumps({"sample_id": "math-1", "response": "4"}) + "\n", encoding="utf-8"
    )

    report = evaluate_mathvista_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.details["profile_validation"]["complete"] is False

    with pytest.raises(ValueError, match="Incomplete MathVista profile"):
        evaluate_mathvista_files(
            samples_jsonl=str(samples),
            predictions_jsonl=str(predictions),
            require_complete_profile=True,
        )


def test_mme_default_metric_is_acc(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    import json

    rows = [
        {
            "sample_id": f"mme-{position}",
            "dataset": "MME",
            "split": "test",
            "question": "Is the answer yes?",
            "images": [{"path": str(image)}],
            "answer": "Yes",
            "task_type": "yes_no",
            "metadata": {"pair_id": "pair-1", "pair_position": position, "category": "test"},
        }
        for position in (0, 1)
    ]
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    predictions.write_text(
        "".join(
            json.dumps({"sample_id": f"mme-{position}", "response": "Yes"}) + "\n"
            for position in (0, 1)
        ),
        encoding="utf-8",
    )

    report = evaluate_mme_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.metric == "acc"
    assert report.score == 1.0
