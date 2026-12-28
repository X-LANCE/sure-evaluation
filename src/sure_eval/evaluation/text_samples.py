"""Canonical JSONL contracts for text benchmark samples and predictions.

This is the text-chain counterpart of the vision chain's ``vision_samples.py``:
dataset converters materialize references into the sample contract, model
adapters emit the prediction contract, and scoring nodes consume aligned rows.

The contracts intentionally reuse the field names already in use across
``nodes/scoring/*`` (``instance_id`` as the alignment key, ``prediction.text``,
``status``, ``protocol``, ``usage``, ``runtime``) rather than introducing a
second vocabulary.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


class TextSampleJsonlError(ValueError):
    """Raised when a text benchmark JSONL file violates its contract."""


TEXT_TASK_TYPES = frozenset(
    {"text_generation", "text_qa", "text_classification", "text_summarization"}
)

# Finish reasons that indicate a generation was cut off before a natural stop.
# Mirrors the vision chain's TRUNCATED_FINISH_REASONS.
TRUNCATED_FINISH_REASONS = frozenset(
    {"length", "max_tokens", "max_new_tokens", "token_limit", "truncated"}
)


def is_truncated_finish_reason(finish_reason: str | None) -> bool:
    """Return whether a prediction finish reason indicates a truncated response."""

    return str(finish_reason or "").strip().casefold() in TRUNCATED_FINISH_REASONS


@dataclass(frozen=True)
class TextSample:
    """One canonical text benchmark reference sample."""

    instance_id: str
    task: str
    # Canonical provenance, mirrored from the vision contract. Optional here so
    # existing text manifests keep loading; scoring runs can fill them in to
    # enable profile completeness gating.
    dataset: str = ""
    split: str = ""
    # Metric-specific reference fields. Which one is populated depends on the
    # metric; see the scoring nodes for the exact expectations.
    answer: str | None = None
    answers: tuple[str, ...] = ()
    choices: str = ""
    label: str | None = None
    summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TextPrediction:
    """One raw model response aligned by ``instance_id``."""

    instance_id: str
    text: str
    status: str = "ok"
    model: str = ""
    finish_reason: str = ""
    protocol: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def read_text_samples_jsonl(
    path: str | Path,
    *,
    require_reference: bool = True,
) -> list[TextSample]:
    """Read and validate a canonical text reference manifest.

    ``require_reference`` enforces that every row carries at least one reference
    field (``answer``/``answers``/``label``/``summary``), which is what an
    evaluation run needs; set it to ``False`` only for round-trip/contract tests.
    """

    source = Path(path)
    if not source.exists():
        raise TextSampleJsonlError(f"JSONL file not found: {source}")
    rows = _read_rows(source)
    samples: list[TextSample] = []
    seen: set[str] = set()
    for row, line_no in rows:
        instance_id = _required_string(row, "instance_id", line_no)
        if instance_id in seen:
            _fail(line_no, f"duplicate instance_id: {instance_id}")
        seen.add(instance_id)
        task = _required_string(row, "task", line_no)
        if task not in TEXT_TASK_TYPES:
            _fail(line_no, f"task must be one of {sorted(TEXT_TASK_TYPES)}")

        dataset = row.get("dataset", "")
        if not isinstance(dataset, str):
            _fail(line_no, "dataset must be a string when present")
        split = row.get("split", "")
        if not isinstance(split, str):
            _fail(line_no, "split must be a string when present")

        answer = row.get("answer")
        if answer is not None and not isinstance(answer, str):
            _fail(line_no, "answer must be a string when present")
        answers = _string_list(row.get("answers"), "answers", line_no)
        choices = row.get("choices", "")
        if not isinstance(choices, str):
            _fail(line_no, "choices must be a string of letters when present")
        label = row.get("label")
        if label is not None and not isinstance(label, str):
            _fail(line_no, "label must be a string when present")
        summary = row.get("summary")
        if summary is not None and not isinstance(summary, str):
            _fail(line_no, "summary must be a string when present")

        if require_reference and not (
            answer is not None or answers or label is not None or summary is not None
        ):
            _fail(line_no, "a reference field (answer/answers/label/summary) is required")

        samples.append(
            TextSample(
                instance_id=instance_id,
                task=task,
                dataset=dataset,
                split=split,
                answer=answer,
                answers=tuple(answers),
                choices=choices,
                label=label,
                summary=summary,
                metadata=_metadata(row.get("metadata"), line_no),
            )
        )
    return samples


def read_text_predictions_jsonl(path: str | Path) -> list[TextPrediction]:
    """Read and validate model adapter output JSONL."""

    source = Path(path)
    if not source.exists():
        raise TextSampleJsonlError(f"JSONL file not found: {source}")
    rows = _read_rows(source)
    predictions: list[TextPrediction] = []
    seen: set[str] = set()
    for row, line_no in rows:
        instance_id = _required_string(row, "instance_id", line_no)
        if instance_id in seen:
            _fail(line_no, f"duplicate instance_id: {instance_id}")
        seen.add(instance_id)
        status = row.get("status", "ok")
        if status not in ("ok", "error"):
            _fail(line_no, "status must be 'ok' or 'error'")

        prediction = row.get("prediction")
        if not isinstance(prediction, dict):
            _fail(line_no, "prediction must be an object")
        text = prediction.get("text")
        if status == "ok" and not isinstance(text, str):
            _fail(line_no, "prediction.text is required and must be a string for ok rows")

        finish_reason = prediction.get("finish_reason", "")
        if not isinstance(finish_reason, str):
            _fail(line_no, "prediction.finish_reason must be a string when present")
        # Accept the vision chain's ``model_id`` as an alias for ``model`` so
        # harness adapters can share one vocabulary without forking the reader.
        model = row.get("model", row.get("model_id", ""))
        protocol = row.get("protocol", "")
        if not isinstance(model, str) or not isinstance(protocol, str):
            _fail(line_no, "model and protocol must be strings when present")
        usage = _object(row.get("usage"), "usage", line_no)
        runtime = _object(row.get("runtime"), "runtime", line_no)
        latency_ms = row.get("latency_ms")
        if latency_ms is not None and (
            isinstance(latency_ms, bool)
            or not isinstance(latency_ms, (int, float))
            or not math.isfinite(float(latency_ms))
        ):
            _fail(line_no, "latency_ms must be a finite number when present")

        predictions.append(
            TextPrediction(
                instance_id=instance_id,
                text=text if isinstance(text, str) else "",
                status=status,
                model=model,
                finish_reason=finish_reason,
                protocol=protocol,
                usage=usage,
                runtime=runtime,
                latency_ms=float(latency_ms) if latency_ms is not None else None,
                metadata=_metadata(row.get("metadata"), line_no),
            )
        )
    return predictions


def align_text_predictions(
    samples: Iterable[TextSample], predictions: Iterable[TextPrediction]
) -> list[tuple[TextSample, TextPrediction]]:
    """Align predictions to samples and reject missing or extra IDs."""

    sample_rows = list(samples)
    prediction_rows = list(predictions)
    sample_ids = {sample.instance_id for sample in sample_rows}
    prediction_ids = {prediction.instance_id for prediction in prediction_rows}
    missing = sorted(sample_ids - prediction_ids)
    extra = sorted(prediction_ids - sample_ids)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        raise TextSampleJsonlError("prediction/sample key mismatch: " + ", ".join(details))
    by_id = {prediction.instance_id: prediction for prediction in prediction_rows}
    return [(sample, by_id[sample.instance_id]) for sample in sample_rows]


def _read_rows(path: Path) -> list[tuple[dict[str, Any], int]]:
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
        raise TextSampleJsonlError(f"JSONL file contains no rows: {path}")
    return rows


def _required_string(row: dict[str, Any], field: str, line_no: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        _fail(line_no, f"{field} is required and must be a nonempty string")
    return value


def _string_list(value: Any, field: str, line_no: int) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        _fail(line_no, f"{field} must be a list of nonempty strings")
    return list(value)


def _object(value: Any, field: str, line_no: int) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail(line_no, f"{field} must be an object when present")
    return dict(value)


def _metadata(value: Any, line_no: int) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail(line_no, "metadata must be an object when present")
    return dict(value)


def _fail(line_no: int, message: str) -> None:
    raise TextSampleJsonlError(f"line {line_no}: {message}")


# Re-export so consumers can keep a single import site when they need the
# low-level JSONL reader used by the scoring nodes.
__all__ = [
    "TextSampleJsonlError",
    "TEXT_TASK_TYPES",
    "TRUNCATED_FINISH_REASONS",
    "is_truncated_finish_reason",
    "TextSample",
    "TextPrediction",
    "read_text_samples_jsonl",
    "read_text_predictions_jsonl",
    "align_text_predictions",
]
