import json

from sure_eval.evaluation.tasks.mathvista.pipeline import evaluate_mathvista_files


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_mathvista_pipeline_handles_float_precision_and_breakdowns(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            {
                "sample_id": "mathvista-testmini-1",
                "dataset": "MathVista",
                "split": "testmini",
                "question": "Choose",
                "images": [{"path": str(image)}],
                "choices": ["red", "blue"],
                "answer": "blue",
                "task_type": "multiple_choice",
                "metadata": {"answer_type": "text", "question_type": "multi_choice", "source": "X", "category": "C", "task": "T", "skills": ["S"]},
            },
            {
                "sample_id": "mathvista-testmini-2",
                "dataset": "MathVista",
                "split": "testmini",
                "question": "Number",
                "images": [{"path": str(image)}],
                "answer": "1.2",
                "task_type": "numeric",
                "metadata": {"answer_type": "float", "precision": 1, "question_type": "free_form", "source": "X", "category": "C", "task": "T", "skills": ["S"]},
            },
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "mathvista-testmini-1", "response": "B"},
            {"sample_id": "mathvista-testmini-2", "response": "The answer is 1.24"},
        ],
    )
    report = evaluate_mathvista_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.score == 1.0
    assert report.pipeline_id == "mathvista.any.accuracy.mathvista_accuracy_v1"
    assert report.details["scoring_result"]["breakdowns"]["answer_type"]["float"]["accuracy"] == 1.0
