import json

from sure_eval.evaluation.tasks.chartqa.pipeline import evaluate_chartqa_files


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _sample(sample_id, answer, image, *, task_type, answer_kind, chartqa_type="human_test"):
    return {
        "sample_id": sample_id,
        "dataset": "ChartQA",
        "split": "test",
        "question": "What is the answer?",
        "images": [{"path": str(image), "role": "chart"}],
        "answer": answer,
        "task_type": task_type,
        "metadata": {
            "chartqa_type": chartqa_type,
            "answer_kind": answer_kind,
        },
    }


def test_chartqa_relaxed_accuracy_handles_numeric_and_text_answers(tmp_path):
    image = tmp_path / "chart.png"
    image.write_bytes(b"chart")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            _sample("chart-1", "100", image, task_type="numeric", answer_kind="numeric"),
            _sample("chart-2", "United States", image, task_type="free_form", answer_kind="text"),
            _sample("chart-3", "50", image, task_type="numeric", answer_kind="numeric", chartqa_type="augmented_test"),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "chart-1", "response": "The answer is 104"},
            {"sample_id": "chart-2", "response": "united states"},
            {"sample_id": "chart-3", "response": "54"},
        ],
    )
    report = evaluate_chartqa_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.score == 2 / 3
    assert report.details["scoring_result"]["numeric_accuracy"] == 0.5
    assert report.details["scoring_result"]["text_accuracy"] == 1.0
    assert report.details["scoring_result"]["source_type_scores"]["augmented_test"]["accuracy"] == 0.0
    assert report.pipeline_id == "chartqa.any.relaxed_accuracy.chartqa_relaxed_v1"
