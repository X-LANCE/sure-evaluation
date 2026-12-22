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
    assert report.pipeline_id == "ocrbench.any.ocrbench_score.conversion_vision_ocrbench_test_v1.ocrbench_score_v2"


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
    assert report.pipeline_id == "docvqa.any.anls.conversion_vision_docvqa_validation_v1.docvqa_anls_v2"


def test_ocrbench_tolerates_formatting_without_overly_loose_matching(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            _sample("ocr-p1", "OCRBench", "iZombie Omnibus", image, references=["iZombie Omnibus"]),
            _sample("ocr-p2", "OCRBench", "1055", image, references=["1055"]),
            _sample("ocr-p3", "OCRBench", "Microsoft Windows XP", image, references=["Microsoft Windows XP"]),
            _sample("ocr-m1", "OCRBench", "( 3 x + y ) ( 3 x - y ) = 0", image, references=["( 3 x + y ) ( 3 x - y ) = 0"]),
            _sample("ocr-m2", "OCRBench", "x+y=2", image, references=["x+y=2"]),
            _sample("ocr-g1", "OCRBench", "10628", image, references=["10628"]),
            _sample("ocr-g2", "OCRBench", "A.", image, references=["A."]),
            _sample("ocr-g3", "OCRBench", "eergdanle", image, references=["eergdanle"]),
            _sample("ocr-g4", "OCRBench", "U.S.", image, references=["U.S."]),
            _sample("ocr-g5", "OCRBench", "3.14", image, references=["3.14"]),
            _sample("ocr-g6", "OCRBench", "x+y=2", image, references=["x+y=2"]),
            _sample("ocr-g7", "OCRBench", "18:30", image, references=["18:30"]),
            _sample("ocr-g8", "OCRBench", "ab-5", image, references=["ab-5"]),
        ],
    )
    _write(
        predictions,
        [
            {"sample_id": "ocr-p1", "response": 'The title is **"iZombie: Omnibus"**.'},
            {"sample_id": "ocr-p2", "response": "the value is 1,055 million"},
            {"sample_id": "ocr-p3", "response": "Designed for Microsoft Windows® XP"},
            {"sample_id": "ocr-m1", "response": "$$(3x + y)(3x - y) = 0$$"},
            {"sample_id": "ocr-m2", "response": "x + y = 2"},
            {"sample_id": "ocr-g1", "response": "106.28"},
            {"sample_id": "ocr-g2", "response": "a cat"},
            {"sample_id": "ocr-g3", "response": "eer gdanle"},
            {"sample_id": "ocr-g4", "response": "because"},
            {"sample_id": "ocr-g5", "response": "3 14"},
            {"sample_id": "ocr-g6", "response": "x y 2"},
            {"sample_id": "ocr-g7", "response": "1830"},
            {"sample_id": "ocr-g8", "response": "ab 5"},
        ],
    )
    report = evaluate_ocrbench_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )
    result = report.details["scoring_result"]
    assert result["correct"] == 5
    assert {row["sample_id"] for row in result["per_sample"] if row["correct"]} == {
        "ocr-p1", "ocr-p2", "ocr-p3", "ocr-m1", "ocr-m2",
    }


def test_ocrbench_and_docvqa_treat_truncated_predictions_as_wrong(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    ocr_samples = tmp_path / "ocr_samples.jsonl"
    ocr_predictions = tmp_path / "ocr_predictions.jsonl"
    _write(
        ocr_samples,
        [_sample("ocr-trunc", "OCRBench", "CENTRE", image, references=["CENTRE"])],
    )
    _write(
        ocr_predictions,
        [{"sample_id": "ocr-trunc", "response": "CENTRE", "finish_reason": "length"}],
    )
    ocr = evaluate_ocrbench_files(
        samples_jsonl=str(ocr_samples), predictions_jsonl=str(ocr_predictions)
    )
    assert ocr.score == 0.0
    assert ocr.details["scoring_result"]["truncated_predictions"] == 1
    assert ocr.details["scoring_result"]["per_sample"][0]["reason"] == "truncated_response"

    doc_samples = tmp_path / "doc_samples.jsonl"
    doc_predictions = tmp_path / "doc_predictions.jsonl"
    _write(
        doc_samples,
        [_sample("doc-trunc", "DocVQA", "0.28", image, references=["0.28"], question_types=["others"])],
    )
    _write(
        doc_predictions,
        [{"sample_id": "doc-trunc", "response": "0.28", "finish_reason": "length"}],
    )
    doc = evaluate_docvqa_files(
        samples_jsonl=str(doc_samples), predictions_jsonl=str(doc_predictions)
    )
    assert doc.score == 0.0
    assert doc.details["scoring_result"]["truncated_predictions"] == 1
    assert doc.details["scoring_result"]["per_sample"][0]["reason"] == "truncated_response"
