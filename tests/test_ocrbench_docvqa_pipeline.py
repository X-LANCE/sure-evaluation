import json

from sure_eval.evaluation.tasks.docvqa.pipeline import evaluate_docvqa_files
from sure_eval.evaluation.tasks.ocrbench.pipeline import evaluate_ocrbench_files


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _sample(sample_id, dataset, answer, image, *, references, question_types=None):
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "split": "test" if dataset == "OCRBench" else "validation",
        "question": "Read the answer",
        "images": [{"path": str(image)}],
        "answer": answer,
        "task_type": "free_form",
        "metadata": {
            "reference_answers": references,
            "source_dataset": "IIIT5K" if dataset == "OCRBench" else "DocVQA",
            "question_type": "Regular Text Recognition" if dataset == "OCRBench" else "",
            "question_types": question_types or [],
        },
    }


def test_ocrbench_uses_normalized_multi_reference_substring_score(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            _sample("ocr-1", "OCRBench", "CENTRE", image, references=["CENTRE"]),
            _sample("ocr-2", "OCRBench", "friend", image, references=["FRIEND"]),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "ocr-1", "response": "The word is centre."},
            {"sample_id": "ocr-2", "response": "unknown"},
        ],
    )
    report = evaluate_ocrbench_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.score == 0.5
    assert report.details["scoring_result"]["score_100"] == 50.0
    assert report.pipeline_id == "ocrbench.any.ocrbench_score.ocrbench_score_v1"


def test_docvqa_reports_anls_and_exact_accuracy(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            _sample(
                "doc-1",
                "DocVQA",
                "university of california",
                image,
                references=["university of california", "University of California"],
                question_types=["others"],
            ),
            _sample(
                "doc-2", "DocVQA", "0.28", image, references=["0.28"], question_types=["figure/diagram"]
            ),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "doc-1", "response": "University of California"},
            {"sample_id": "doc-2", "response": "unknown"},
        ],
    )
    report = evaluate_docvqa_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    assert report.score == 0.5
    assert report.details["scoring_result"]["exact_accuracy"] == 0.5
    assert report.details["scoring_result"]["question_type_scores"]["others"]["anls"] == 1.0
    assert report.pipeline_id == "docvqa.any.anls.docvqa_anls_v1"
