import json

import pytest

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
    assert report.pipeline_id == "mmbench.any.circular_accuracy.conversion_vision_mmbench_en_dev_v2.mmbench_circular_v2"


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
    assert report.pipeline_id == "mmmu.any.accuracy.conversion_vision_mmmu_validation_v1.mmmu_accuracy_v2"


def test_mmmu_open_scoring_matches_official_substring_and_numeric_rules(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    _write(
        samples,
        [
            {
                **_mc_sample("mmmu-open-text", "A", subject="Biology", qtype="open", image_path=image),
                "task_type": "free_form",
                "choices": [],
                "answer": "Transformation",
            },
            {
                **_mc_sample("mmmu-open-number", "A", subject="Chemistry", qtype="open", image_path=image),
                "task_type": "free_form",
                "choices": [],
                "answer": "1.06",
            },
            {
                **_mc_sample("mmmu-open-list", "A", subject="Geography", qtype="open", image_path=image),
                "task_type": "free_form",
                "choices": [],
                "answer": "['Tampa', 'Florida']",
            },
        ],
    )
    _write(
        predictions,
        [
            {
                "sample_id": "mmmu-open-text",
                "response": "The process illustrated is transformation of the input.",
            },
            {
                "sample_id": "mmmu-open-number",
                "response": "The calculated initial deflection is 1.06 inches.",
            },
            {
                "sample_id": "mmmu-open-list",
                "response": "The map shows Clearwater Beach, Florida.",
            },
        ],
    )

    report = evaluate_mmmu_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )

    assert report.score == 1.0
    scoring = report.details["scoring_result"]
    assert scoring["question_type_scores"]["open"]["correct"] == 3
    assert all(row["reason"] == "mmmu_open_match" for row in scoring["per_sample"])


def test_mmmu_domain_accuracy_weights_questions(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    subjects = ["Agriculture", "Materials", "Materials", "Psychology", "Unmapped"]
    samples = [_mc_sample(str(i), "A", subject=subject, image_path=image) for i, subject in enumerate(subjects)]
    predictions = [{"sample_id": str(i), "response": answer} for i, answer in enumerate(["A", "B", "", "A", "B"])]
    _write(tmp_path / "samples.jsonl", samples)
    _write(tmp_path / "predictions.jsonl", predictions)
    scoring = evaluate_mmmu_files(
        samples_jsonl=str(tmp_path / "samples.jsonl"), predictions_jsonl=str(tmp_path / "predictions.jsonl")
    ).details["scoring_result"]
    assert scoring["domain_scores"] == {
        "Tech and Engineering": {"correct": 1, "total": 3, "accuracy": 1 / 3},
        "Humanities and Social Science": {"correct": 1, "total": 1, "accuracy": 1.0},
        "unclassified": {"correct": 0, "total": 1, "accuracy": 0.0},
    }
    assert sum(domain["total"] for domain in scoring["domain_scores"].values()) == scoring["total"]


@pytest.mark.parametrize(
    ("answer", "response", "correct"),
    [
        ("8", "We considered 8, but the final answer is 9.", False),
        ("8", "We considered 8.\nThe answer is 9.", False),
        ("8", "8\nThe final result is 9.", False),
        ("8", "8 = 3\nThe result is 9.", False),
        ("9", "The result is x = 9.", True),
        ("C", "The answer is camera.", False),
        ("C", "The answer is C.", True),
        ("C", "C", True),
        ("C", "The answer is (C).", False),
        ("1.06", "The answer is 1.064 inches.", True),
        ("1.06", "The answer is 1.07 inches.", False),
        ("2000", "The answer is 2,000.", True),
        ("2000", "The answer is 2e3.", True),
        ("0.0016", "The answer is 0.", True),
        ("0.5", "The answer is 50%.", False),
        ("mitosis", "The answer is MITOSIS.", True),
        ("mitosis", "The answer is meiosis.", False),
        ("['24/7', '3.429']", "The answer is 3.43.", True),
        ("['Tampa', 'Florida']", "The answer is Florida.", True),
        ("['Tampa', 'Florida']", "The answer is Texas.", False),
        ("1.06", "   ", False),
    ],
)
def test_mmmu_open_official_edge_cases(tmp_path, answer, response, correct) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    samples = tmp_path / "samples.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    sample = _mc_sample("mmmu-open", answer, qtype="open", image_path=image)
    sample["task_type"] = "free_form"
    sample.pop("choices")
    _write(samples, [sample])
    _write(predictions, [{"sample_id": "mmmu-open", "response": response}])

    report = evaluate_mmmu_files(
        samples_jsonl=str(samples), predictions_jsonl=str(predictions)
    )

    assert report.score == float(correct)
    details = report.details["scoring_result"]
    assert details["invalid_predictions"] == int(not response.strip())
    assert details["per_sample"][0]["prediction"]["valid"] == bool(response.strip())
    assert "parsed_prediction" in details["per_sample"][0]
