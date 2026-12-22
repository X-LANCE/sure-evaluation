import json

from sure_eval.evaluation.tasks.cvbench_2d.pipeline import evaluate_cvbench_2d_files
from sure_eval.evaluation.tasks.cvbench_3d.pipeline import evaluate_cvbench_3d_files


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _sample(sample_id, dataset, dimension, source, task, answer, image):
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "split": "test",
        "question": "Choose one",
        "images": [{"path": str(image)}],
        "choices": ["first", "second"],
        "answer": answer,
        "task_type": "multiple_choice",
        "metadata": {"dimension": dimension, "source": source, "task": task},
    }


def test_cvbench_2d_uses_source_macro_accuracy(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            _sample("a", "CV-Bench-2D", "2D", "ADE20K", "Count", "A", image),
            _sample("b", "CV-Bench-2D", "2D", "ADE20K", "Relation", "B", image),
            _sample("c", "CV-Bench-2D", "2D", "COCO", "Count", "A", image),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "a", "response": "A"},
            {"sample_id": "b", "response": "A"},
            {"sample_id": "c", "response": "A"},
        ],
    )
    report = evaluate_cvbench_2d_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.score == 0.75
    assert report.details["scoring_result"]["accuracy"] == 2 / 3
    assert report.pipeline_id == "cvbench_2d.any.accuracy.conversion_vision_cvbench_2d_v1.cvbench_accuracy_v2"


def test_cvbench_3d_reports_depth_and_distance(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            _sample("a", "CV-Bench-3D", "3D", "Omni3D", "Depth", "A", image),
            _sample("b", "CV-Bench-3D", "3D", "Omni3D", "Distance", "B", image),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "a", "response": "A"},
            {"sample_id": "b", "response": "A"},
        ],
    )
    report = evaluate_cvbench_3d_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.score == 0.5
    assert set(report.details["scoring_result"]["task_scores"]) == {"Depth", "Distance"}
