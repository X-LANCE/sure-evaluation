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
    assert report.pipeline_id == "mathvista.any.accuracy.conversion_vision_mathvista_testmini_v1.mathvista_accuracy_v2"
    assert report.details["scoring_result"]["breakdowns"]["answer_type"]["float"]["accuracy"] == 1.0


def test_mathvista_integer_requires_exact_integer_value_and_counts_invalid(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    base_sample = {
        "dataset": "MathVista",
        "split": "testmini",
        "question": "Count",
        "images": [{"path": str(image)}],
        "answer": "2",
        "task_type": "numeric",
        "metadata": {
            "answer_type": "integer",
            "question_type": "free_form",
            "source": "X",
            "category": "C",
            "task": "T",
            "skills": ["S"],
        },
    }
    _write(
        samples,
        [
            {**base_sample, "sample_id": "mathvista-testmini-exact"},
            {**base_sample, "sample_id": "mathvista-testmini-truncated"},
            {**base_sample, "sample_id": "mathvista-testmini-invalid"},
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "mathvista-testmini-exact", "response": "Final Answer: 2.0"},
            {"sample_id": "mathvista-testmini-truncated", "response": "The answer is 2.9"},
            {"sample_id": "mathvista-testmini-invalid", "response": "no number here"},
        ],
    )

    report = evaluate_mathvista_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )

    scoring = report.details["scoring_result"]
    rows = {row["sample_id"]: row for row in scoring["per_sample"]}
    assert report.score == 1 / 3
    assert scoring["invalid_predictions"] == 1
    assert rows["mathvista-testmini-exact"]["correct"] is True
    assert rows["mathvista-testmini-truncated"]["correct"] is False
    assert rows["mathvista-testmini-truncated"]["reason"] == "integer_mismatch"
    assert rows["mathvista-testmini-invalid"]["correct"] is False
    assert rows["mathvista-testmini-invalid"]["reason"] == "invalid_answer"


def test_mathvista_selects_percent_mode_from_sample_scale(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"

    def sample(sample_id, question, answer, answer_type, *, precision=None):
        metadata = {
            "answer_type": answer_type,
            "question_type": "free_form",
            "source": "X",
            "category": "C",
            "task": "T",
            "skills": ["S"],
        }
        if precision is not None:
            metadata["precision"] = precision
        return {
            "sample_id": sample_id,
            "dataset": "MathVista",
            "split": "testmini",
            "question": question,
            "images": [{"path": str(image)}],
            "answer": answer,
            "task_type": "numeric",
            "metadata": metadata,
        }

    _write(
        samples,
        [
            sample("math-pct-int", "What percentage of people like it?", "50", "integer"),
            sample(
                "math-ratio-float",
                "What is the probability?",
                "0.5",
                "float",
                precision=2,
            ),
            sample(
                "math-wrong-percent",
                "What is the probability?",
                "0.5",
                "float",
                precision=2,
            ),
            sample("math-wrong-count", "How many objects are shown?", "2", "integer"),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "math-pct-int", "response": "50%"},
            {"sample_id": "math-ratio-float", "response": "50%"},
            {"sample_id": "math-wrong-percent", "response": "0.5%"},
            {"sample_id": "math-wrong-count", "response": "2%"},
        ],
    )

    report = evaluate_mathvista_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )

    rows = {
        row["sample_id"]: row
        for row in report.details["scoring_result"]["per_sample"]
    }
    assert report.score == 0.5
    assert rows["math-pct-int"]["correct"] is True
    assert rows["math-ratio-float"]["correct"] is True
    assert rows["math-wrong-percent"]["correct"] is False
    assert rows["math-wrong-count"]["correct"] is False
