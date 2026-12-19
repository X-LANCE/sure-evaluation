"""Canonical JSONL contracts for vision benchmark samples and predictions.

Dataset-specific converters should materialize their output into the sample
contract in this module. Model adapters consume that contract and emit the
prediction contract; scoring nodes then apply dataset-specific answer
normalization and aggregation rules.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


class VisionSampleJsonlError(ValueError):
    """Raised when a vision benchmark JSONL file violates its contract."""


VISION_TASK_TYPES = frozenset({"yes_no", "multiple_choice", "free_form", "numeric"})
TRUNCATED_FINISH_REASONS = frozenset(
    {"length", "max_tokens", "max_new_tokens", "token_limit", "truncated"}
)


def is_truncated_finish_reason(finish_reason: str | None) -> bool:
    """Return whether a prediction finish reason indicates a truncated response."""

    return str(finish_reason or "").strip().casefold() in TRUNCATED_FINISH_REASONS


@dataclass(frozen=True)
class VisionImage:
    """One ordered image presented to a model."""

    path: str
    role: str = ""


@dataclass(frozen=True)
class VisionSample:
    """One canonical benchmark sample."""

    sample_id: str
    dataset: str
    split: str
    question: str
    images: tuple[VisionImage, ...]
    task_type: str
    choices: tuple[str, ...] = ()
    answer: str | None = None
    prompt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VisionPrediction:
    """One raw model response aligned by ``sample_id``."""

    sample_id: str
    response: str
    model_id: str = ""
    finish_reason: str = ""
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def read_vision_samples_jsonl(
    path: str | Path,
    *,
    require_answers: bool = True,
    require_images: bool = True,
) -> list[VisionSample]:
    """Read and validate a canonical vision sample manifest.

    Relative image paths are resolved against the manifest directory and are
    returned as absolute paths, matching the audio sample loaders.
    """

    source = Path(path)
    rows = _read_rows(source)
    samples: list[VisionSample] = []
    seen: set[str] = set()
    for row, line_no in rows:
        sample_id = _required_string(row, "sample_id", line_no)
        if sample_id in seen:
            _fail(line_no, f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        dataset = _required_string(row, "dataset", line_no)
        split = _required_string(row, "split", line_no)
        question = _required_string(row, "question", line_no)
        task_type = _required_string(row, "task_type", line_no)
        if task_type not in VISION_TASK_TYPES:
            _fail(line_no, f"task_type must be one of {sorted(VISION_TASK_TYPES)}")

        answer = row.get("answer")
        if require_answers and (
            answer is None or not isinstance(answer, str) or not answer.strip()
        ):
            _fail(line_no, "answer is required for an evaluation sample")
        if answer is not None and not isinstance(answer, str):
            _fail(line_no, "answer must be a string when present")

        choices = _choices(row.get("choices"), line_no)
        if task_type == "multiple_choice" and not choices:
            _fail(line_no, "choices are required for multiple_choice samples")

        images = _images(
            row.get("images"),
            source,
            line_no,
            require_images=require_images,
        )
        metadata = _metadata(row.get("metadata"), line_no)
        prompt = row.get("prompt", "")
        if not isinstance(prompt, str):
            _fail(line_no, "prompt must be a string when present")
        samples.append(
            VisionSample(
                sample_id=sample_id,
                dataset=dataset,
                split=split,
                question=question,
                images=tuple(images),
                task_type=task_type,
                choices=choices,
                answer=answer,
                prompt=prompt,
                metadata=metadata,
            )
        )
    return samples


def read_vision_predictions_jsonl(path: str | Path) -> list[VisionPrediction]:
    """Read and validate model adapter output JSONL."""

    rows = _read_rows(Path(path))
    predictions: list[VisionPrediction] = []
    seen: set[str] = set()
    for row, line_no in rows:
        sample_id = _required_string(row, "sample_id", line_no)
        if sample_id in seen:
            _fail(line_no, f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        response = row.get("response")
        if not isinstance(response, str):
            _fail(line_no, "response is required and must be a string")
        model_id = row.get("model_id", "")
        finish_reason = row.get("finish_reason", "")
        if not isinstance(model_id, str) or not isinstance(finish_reason, str):
            _fail(line_no, "model_id and finish_reason must be strings when present")
        latency_ms = row.get("latency_ms")
        if latency_ms is not None and (
            isinstance(latency_ms, bool)
            or not isinstance(latency_ms, (int, float))
            or not math.isfinite(float(latency_ms))
        ):
            _fail(line_no, "latency_ms must be a finite number when present")
        metadata = _metadata(row.get("metadata"), line_no)
        predictions.append(
            VisionPrediction(
                sample_id=sample_id,
                response=response,
                model_id=model_id,
                finish_reason=finish_reason,
                latency_ms=float(latency_ms) if latency_ms is not None else None,
                metadata=metadata,
            )
        )
    return predictions


def align_vision_predictions(
    samples: Iterable[VisionSample], predictions: Iterable[VisionPrediction]
) -> list[tuple[VisionSample, VisionPrediction]]:
    """Align predictions to samples and reject missing or extra IDs."""

    sample_rows = list(samples)
    prediction_rows = list(predictions)
    sample_ids = {sample.sample_id for sample in sample_rows}
    prediction_ids = {prediction.sample_id for prediction in prediction_rows}
    missing = sorted(sample_ids - prediction_ids)
    extra = sorted(prediction_ids - sample_ids)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        raise VisionSampleJsonlError("prediction/sample key mismatch: " + ", ".join(details))
    by_id = {prediction.sample_id: prediction for prediction in prediction_rows}
    return [(sample, by_id[sample.sample_id]) for sample in sample_rows]


def _read_rows(path: Path) -> list[tuple[dict[str, Any], int]]:
    if not path.exists():
        raise VisionSampleJsonlError(f"JSONL file not found: {path}")
    rows: list[tuple[dict[str, Any], int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                _fail(line_no, f"invalid JSON: {exc.msg}")
            if not isinstance(row, dict):
                _fail(line_no, "row must be a JSON object")
            rows.append((row, line_no))
    if not rows:
        raise VisionSampleJsonlError(f"JSONL file contains no rows: {path}")
    return rows


def _required_string(row: dict[str, Any], field: str, line_no: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        _fail(line_no, f"{field} is required and must be a nonempty string")
    return value


def _choices(value: Any, line_no: int) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        _fail(line_no, "choices must be a list of nonempty strings")
    return tuple(value)


def _images(
    value: Any,
    manifest_path: Path,
    line_no: int,
    *,
    require_images: bool,
) -> list[VisionImage]:
    if not isinstance(value, list) or not value:
        _fail(line_no, "images must be a nonempty list")
    images: list[VisionImage] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            _fail(line_no, f"images[{index}] must be an object")
        path_value = item.get("path")
        if not isinstance(path_value, str) or not path_value.strip():
            _fail(line_no, f"images[{index}].path is required")
        image_path = Path(path_value).expanduser()
        if not image_path.is_absolute():
            image_path = manifest_path.parent / image_path
        image_path = image_path.resolve()
        if require_images and not image_path.is_file():
            _fail(line_no, f"images[{index}] file not found: {image_path}")
        role = item.get("role", "")
        if not isinstance(role, str):
            _fail(line_no, f"images[{index}].role must be a string when present")
        images.append(VisionImage(path=str(image_path), role=role))
    return images


def _metadata(value: Any, line_no: int) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail(line_no, "metadata must be an object when present")
    return dict(value)


def _fail(line_no: int, message: str) -> None:
    raise VisionSampleJsonlError(f"line {line_no}: {message}")
