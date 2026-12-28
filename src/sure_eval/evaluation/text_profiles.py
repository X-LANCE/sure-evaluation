"""Benchmark profile completeness checks for text evaluation tasks.

This is the text-chain counterpart of ``vision_profiles.py``: before a score is
trusted, the aligned sample set must match the canonical benchmark split. The
check is non-destructive — it reports ``complete: false`` with an ``issues``
list rather than raising, so it can drive a CLI gate or a report warning.

Only ``numeric_exact_match`` (GSM8K) pins a hard total today. The other text
routes accept multiple upstream datasets, so their profiles only check the
``dataset``/``split`` provenance fields when a manifest fills them in.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from .text_samples import TextSample
from .text_verifier import read_rows

_PROFILES: dict[str, dict[str, Any]] = {
    "numeric_exact_match": {
        "profile_id": "gsm8k_test",
        "metric": "numeric_exact_match",
        "dataset": "GSM8K",
        "split": "test",
        "expected_total": 1319,
    },
}


def validate_text_profile(metric: str, samples: Iterable[TextSample]) -> dict[str, Any]:
    """Compare samples with the canonical benchmark profile without raising.

    Metrics without a pinned profile return ``complete: True`` with a ``note``,
    so a CLI gate that requires completeness is a no-op for them rather than a
    false failure.
    """

    sample_rows = list(samples)
    spec = _PROFILES.get(metric)
    if spec is None:
        return {
            "profile_id": None,
            "metric": metric,
            "complete": True,
            "expected": {},
            "actual": {"total": len(sample_rows)},
            "issues": [],
            "note": "no pinned profile for this metric",
        }
    issues: list[str] = []

    expected_total = int(spec.get("expected_total", 0))
    if expected_total and len(sample_rows) != expected_total:
        issues.append(f"sample count mismatch: expected {expected_total}, got {len(sample_rows)}")

    actual: dict[str, Any] = {"total": len(sample_rows)}
    expected: dict[str, Any] = {"total": expected_total or len(sample_rows)}

    # Provenance checks only apply when the manifest actually carries
    # dataset/split fields; empty strings mean "not filled in" and are skipped.
    dataset_counts = Counter(sample.dataset for sample in sample_rows if sample.dataset)
    split_counts = Counter(sample.split for sample in sample_rows if sample.split)
    if dataset_counts:
        expected_dataset = str(spec.get("dataset", ""))
        actual["datasets"] = dict(sorted(dataset_counts.items()))
        expected["dataset"] = expected_dataset
        if set(dataset_counts) != {expected_dataset}:
            issues.append(
                f"dataset mismatch: expected only {expected_dataset!r}, got {dict(dataset_counts)!r}"
            )
    if split_counts:
        expected_split = str(spec.get("split", ""))
        actual["splits"] = dict(sorted(split_counts.items()))
        expected["split"] = expected_split
        if set(split_counts) != {expected_split}:
            issues.append(
                f"split mismatch: expected only {expected_split!r}, got {dict(split_counts)!r}"
            )

    return {
        "profile_id": spec["profile_id"],
        "metric": metric,
        "complete": not issues,
        "expected": expected,
        "actual": actual,
        "issues": issues,
    }


def validate_text_profile_from_refs(
    metric: str,
    ref_file: str,
    *,
    task: str,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Validate a reference JSONL against the metric's profile.

    The scoring reference files carry ``instance_id`` plus metric-specific
    reference fields, but not the ``task``/``dataset``/``split`` provenance that
    the canonical sample contract carries. This helper reconstructs minimal
    ``TextSample`` rows from the reference file so profile gating works against
    the same files the scoring nodes already consume.

    When ``require_complete`` is set and the profile is incomplete, raise
    ``ValueError`` so the CLI gate fails the run.
    """

    rows = read_rows(ref_file)
    samples = [
        TextSample(
            instance_id=str(instance_id),
            task=task,
            dataset=row.get("dataset") or "",
            split=row.get("split") or "",
            answer=row.get("answer"),
            answers=tuple(row.get("answers") or ()),
            choices=row.get("choices") or "",
            label=row.get("label"),
            summary=row.get("summary"),
        )
        for instance_id, row in rows.items()
    ]
    validation = validate_text_profile(metric, samples)
    if require_complete and not validation["complete"]:
        issues = "; ".join(validation["issues"]) or "unknown"
        raise ValueError(f"Incomplete {metric} profile: {issues}")
    return validation
