from __future__ import annotations

import json

import pytest

from sure_eval.evaluation.vision_samples import (
    VisionSampleJsonlError,
    align_vision_predictions,
    read_vision_predictions_jsonl,
    read_vision_samples_jsonl,
)


def _write(path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_vision_sample_loader_resolves_ordered_images_and_validates_fields(tmp_path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    manifest = tmp_path / "samples.jsonl"
    _write(
        manifest,
        [
            {
                "sample_id": "m1",
                "dataset": "CV-Bench",
                "split": "test",
                "question": "Which object is closer?",
                "images": [
                    {"path": "first.png", "role": "image_1"},
                    {"path": "second.png", "role": "image_2"},
                ],
                "choices": ["A", "B"],
                "answer": "A",
                "task_type": "multiple_choice",
            }
        ],
    )

    samples = read_vision_samples_jsonl(manifest)

    assert samples[0].images[0].path == str(first.resolve())
    assert samples[0].images[1].role == "image_2"
    assert samples[0].choices == ("A", "B")


def test_vision_prediction_alignment_rejects_missing_and_extra_ids(tmp_path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    manifest = tmp_path / "samples.jsonl"
    _write(
        manifest,
        [
            {
                "sample_id": "m1",
                "dataset": "MME",
                "split": "test",
                "question": "Is this code?",
                "images": [{"path": "image.png"}],
                "answer": "Yes",
                "task_type": "yes_no",
            }
        ],
    )
    predictions_path = tmp_path / "predictions.jsonl"
    _write(predictions_path, [{"sample_id": "m2", "response": "No"}])

    samples = read_vision_samples_jsonl(manifest)
    predictions = read_vision_predictions_jsonl(predictions_path)
    with pytest.raises(VisionSampleJsonlError, match="prediction/sample key mismatch"):
        align_vision_predictions(samples, predictions)


def test_vision_sample_loader_rejects_missing_image_and_invalid_choice(tmp_path) -> None:
    manifest = tmp_path / "samples.jsonl"
    _write(
        manifest,
        [
            {
                "sample_id": "m1",
                "dataset": "MMMU",
                "split": "validation",
                "question": "Choose one",
                "images": [{"path": "missing.png"}],
                "answer": "A",
                "task_type": "multiple_choice",
            }
        ],
    )

    with pytest.raises(VisionSampleJsonlError, match="choices are required"):
        read_vision_samples_jsonl(manifest)
