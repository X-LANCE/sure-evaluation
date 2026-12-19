import json

from sure_eval.evaluation.tasks.mme.pipeline import evaluate_mme_files
from sure_eval.evaluation.vision_answers import score_vision_response


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _sample(sample_id, pair_id, position, category, answer, image_path):
    return {
        "sample_id": sample_id,
        "dataset": "MME",
        "split": "test",
        "question": "Is this true?",
        "images": [{"path": str(image_path)}],
        "choices": ["Yes", "No"],
        "answer": answer,
        "task_type": "yes_no",
        "metadata": {
            "pair_id": pair_id,
            "pair_position": position,
            "category": category,
        },
    }


def test_mme_pipeline_reports_acc_and_acc_plus(tmp_path) -> None:
    samples_path = tmp_path / "samples.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"image")
    _write(
        samples_path,
        [
            _sample("a", "pair-a", 0, "existence", "Yes", image_path),
            _sample("b", "pair-a", 1, "existence", "No", image_path),
            _sample("c", "pair-b", 0, "count", "Yes", image_path),
            _sample("d", "pair-b", 1, "count", "No", image_path),
        ],
    )
    _write(
        predictions_path,
        [
            {"sample_id": "a", "response": "Yes"},
            {"sample_id": "b", "response": "No"},
            {"sample_id": "c", "response": "Yes"},
            {"sample_id": "d", "response": "Yes"},
        ],
    )

    acc = evaluate_mme_files(
        samples_jsonl=str(samples_path),
        predictions_jsonl=str(predictions_path),
        metric="acc",
    )
    pair = evaluate_mme_files(
        samples_jsonl=str(samples_path),
        predictions_jsonl=str(predictions_path),
        metric="acc_plus",
    )

    assert acc.score == 0.75
    assert pair.score == 0.5
    assert acc.details["scoring_result"]["acc_plus"] == 0.5
    assert acc.pipeline_id == "mme.any.acc.conversion_vision_mme_test_v1.mme_accuracy_v2"
    assert pair.pipeline_id == "mme.any.acc_plus.conversion_vision_mme_test_v1.mme_accuracy_v2"

    from sure_eval.evaluation.cli_adapters import build_pipeline_spec, run_pipeline_spec

    pipeline = build_pipeline_spec("mme", metric="acc_plus")
    summary = run_pipeline_spec(
        pipeline,
        output_dir=str(tmp_path / "run-output"),
        samples_jsonl=str(samples_path),
        predictions_jsonl=str(predictions_path),
    )
    assert summary["task"] == "MME"
    assert summary["metric"] == "acc_plus"
    assert summary["score"] == 0.5


def test_mme_answer_processor_self_score_is_correct() -> None:
    from sure_eval.evaluation.vision_samples import VisionSample

    sample = VisionSample(
        sample_id="x",
        dataset="MME",
        split="test",
        question="Is this true?",
        images=(),
        choices=("Yes", "No"),
        answer="Yes",
        task_type="yes_no",
    )
    assert score_vision_response(sample, sample.answer).correct
