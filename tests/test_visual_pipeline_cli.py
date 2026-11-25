"""Exercise exact visual pipeline selection through the public CLI."""

import json

import pytest
from typer.testing import CliRunner

from sure_eval.cli import app


VISUAL_ROUTES = [
    ("mme", "acc"),
    ("mme", "acc_plus"),
    ("mmbench", "circular_accuracy"),
    ("mmmu", "accuracy"),
    ("mathvista", "accuracy"),
    ("ocrbench", "ocrbench_score"),
    ("docvqa", "anls"),
    ("chartqa", "relaxed_accuracy"),
    ("cvbench_2d", "accuracy"),
    ("cvbench_3d", "accuracy"),
]


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _fixtures(task, image, *, incorrect):
    dataset = {
        "mme": "MME", "mmbench": "MMBench", "mmmu": "MMMU",
        "mathvista": "MathVista", "ocrbench": "OCRBench", "docvqa": "DocVQA",
        "chartqa": "ChartQA", "cvbench_2d": "CV-Bench-2D", "cvbench_3d": "CV-Bench-3D",
    }[task]
    multiple_choice = task in {"mmbench", "mmmu", "mathvista", "cvbench_2d", "cvbench_3d"}
    samples, predictions = [], []
    for index in range(2):
        sample_id = f"sample-{index}"
        metadata = {
            "subject": "Accounting", "question_type": "multi_choice",
            "answer_type": "text", "reference_answers": ["blue"],
            "answer_kind": "text", "pair_id": "pair", "pair_position": index,
            "category": "existence", "base_id": 1, "round_id": index,
        }
        if task.startswith("cvbench"):
            metadata.update(
                dimension="2D" if task == "cvbench_2d" else "3D",
                source=("ADE20K", "COCO")[index] if task == "cvbench_2d" else "Omni3D",
                task="Count" if task == "cvbench_2d" else "Depth",
            )
        answer = "B" if multiple_choice else "blue"
        if task == "mme":
            answer = ("Yes", "No")[index]
        sample = {
            "sample_id": sample_id, "dataset": dataset, "split": "test",
            "question": "Choose the answer", "images": [{"path": str(image)}],
            "task_type": "multiple_choice" if multiple_choice else "free_form",
            "answer": answer, "metadata": metadata,
        }
        if multiple_choice:
            sample["choices"] = ["red", "blue"]
        if task == "mme":
            sample["task_type"] = "yes_no"
        response = answer
        if incorrect:
            response = "The answer is A. The answer is B." if multiple_choice else "unknown"
        samples.append(sample)
        predictions.append({"sample_id": sample_id, "response": response})
    groups = [{
        "group_id": "group", "sample_ids": [row["sample_id"] for row in samples],
        "complete": True, "round_count": 2, "expected_round_count": 2,
    }]
    return samples, predictions, groups, multiple_choice


@pytest.mark.parametrize(("task", "metric"), VISUAL_ROUTES)
@pytest.mark.parametrize("incorrect", [False, True])
def test_visual_exact_pipeline_cli_preserves_identity_and_scores(tmp_path, task, metric, incorrect):
    runner = CliRunner()

    def invoke(args):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        return result

    inventory = json.loads(invoke([
        "metric", "routes", task, "--language", "any", "--metric", metric, "--json",
    ]).output)
    pipeline_id = inventory["routes"][0]["pipeline_id"]
    pipeline_path = tmp_path / "pipeline.json"
    invoke([
        "metric", "describe", task, "--pipeline-id", pipeline_id,
        "--output", str(pipeline_path),
    ])
    invoke(["env", "setup", "--pipeline", str(pipeline_path), "--dry-run", "--json"])
    invoke(["env", "check", "--pipeline", str(pipeline_path), "--json"])

    image = tmp_path / "image.png"
    image.write_bytes(b"fixture image")
    samples, predictions, groups, multiple_choice = _fixtures(task, image, incorrect=incorrect)
    samples_path, predictions_path = tmp_path / "samples.jsonl", tmp_path / "predictions.jsonl"
    _write_jsonl(samples_path, samples)
    _write_jsonl(predictions_path, predictions)
    output = tmp_path / "output"
    args = [
        "metric", "run", "--pipeline", str(pipeline_path),
        "--samples-jsonl", str(samples_path), "--predictions-jsonl", str(predictions_path),
        "--output-dir", str(output), "--validate-env", "--json",
    ]
    if task == "mmbench":
        groups_path = tmp_path / "groups.jsonl"
        _write_jsonl(groups_path, groups)
        args.extend(["--groups-jsonl", str(groups_path)])
    invoke(args)

    pipeline = json.loads(pipeline_path.read_text())
    report = json.loads((output / "report.json").read_text())
    description = json.loads((output / "pipeline_description.json").read_text())
    assert report["score"] == (0.0 if incorrect else 1.0)
    assert report["pipeline_id"] == description["pipeline_id"] == pipeline_id
    assert report["computation_node_ids"] == pipeline["computation_node_ids"]
    if incorrect and multiple_choice:
        rows = report["details"]["scoring_result"]["per_sample"]
        assert all(row["reason"] == "ambiguous_choice" for row in rows)
