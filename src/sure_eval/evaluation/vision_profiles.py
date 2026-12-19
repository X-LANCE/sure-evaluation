"""Benchmark profile completeness checks for visual evaluation tasks."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from sure_eval.evaluation.vision_samples import VisionSample


_PROFILES: dict[str, dict[str, Any]] = {
    "mme": {
        "profile_id": "mme_test",
        "dataset": "MME",
        "split": "test",
        "expected_total": 2374,
        "expected_pairs": 1187,
    },
    "mmbench": {
        "profile_id": "mmbench_en_dev",
        "dataset": "MMBench",
        "split": "en/dev",
        "expected_total": 4329,
        "expected_groups": 1164,
        "expected_complete_groups": 1162,
    },
    "mmmu": {
        "profile_id": "mmmu_validation",
        "dataset": "MMMU",
        "split": "validation",
        "expected_total": 900,
        "expected_subject_total": 30,
        "expected_per_subject": 30,
    },
    "mathvista": {
        "profile_id": "mathvista_testmini",
        "dataset": "MathVista",
        "split": "testmini",
        "expected_total": 1000,
    },
    "ocrbench": {
        "profile_id": "ocrbench_test",
        "dataset": "OCRBench",
        "split": "test",
        "expected_total": 1000,
    },
    "docvqa": {
        "profile_id": "docvqa_validation",
        "dataset": "DocVQA",
        "split": "validation",
        "expected_total": 5349,
    },
    "chartqa": {
        "profile_id": "chartqa_test",
        "dataset": "ChartQA",
        "split": "test",
        "expected_total": 2500,
        "expected_answer_kinds": {"numeric": 1915, "text": 481, "yes_no": 104},
    },
    "cvbench_2d": {
        "profile_id": "cvbench_2d",
        "dataset": "CV-Bench-2D",
        "split": "test",
        "dimension": "2D",
        "expected_total": 1438,
        "expected_sources": {"ADE20K": 633, "COCO": 805},
    },
    "cvbench_3d": {
        "profile_id": "cvbench_3d",
        "dataset": "CV-Bench-3D",
        "split": "test",
        "dimension": "3D",
        "expected_total": 1200,
        "expected_sources": {"Omni3D": 1200},
    },
}


def validate_vision_profile(
    task_alias: str,
    samples: Iterable[VisionSample],
    *,
    groups: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare samples with the canonical benchmark profile without raising."""

    sample_rows = list(samples)
    spec = _PROFILES[task_alias]
    issues: list[str] = []
    dataset_counts = Counter(sample.dataset for sample in sample_rows)
    split_counts = Counter(sample.split for sample in sample_rows)
    expected_dataset = str(spec["dataset"])
    expected_split = str(spec["split"])
    if set(dataset_counts) != {expected_dataset}:
        issues.append(
            f"dataset mismatch: expected only {expected_dataset!r}, got {dict(dataset_counts)!r}"
        )
    if set(split_counts) != {expected_split}:
        issues.append(
            f"split mismatch: expected only {expected_split!r}, got {dict(split_counts)!r}"
        )
    expected_total = int(spec["expected_total"])
    if len(sample_rows) != expected_total:
        issues.append(f"sample count mismatch: expected {expected_total}, got {len(sample_rows)}")

    actual: dict[str, Any] = {
        "total": len(sample_rows),
        "datasets": dict(sorted(dataset_counts.items())),
        "splits": dict(sorted(split_counts.items())),
    }
    expected: dict[str, Any] = {
        "total": expected_total,
        "dataset": expected_dataset,
        "split": expected_split,
    }

    if "expected_pairs" in spec:
        pair_ids = {
            sample.metadata.get("pair_id")
            for sample in sample_rows
            if isinstance(sample.metadata.get("pair_id"), str) and sample.metadata.get("pair_id")
        }
        expected_pairs = int(spec["expected_pairs"])
        actual["pairs"] = len(pair_ids)
        expected["pairs"] = expected_pairs
        if len(pair_ids) != expected_pairs:
            issues.append(f"pair count mismatch: expected {expected_pairs}, got {len(pair_ids)}")

    if "expected_groups" in spec:
        group_rows = list(groups or ())
        group_ids = [group.get("group_id") for group in group_rows if isinstance(group, dict)]
        complete_groups = [
            group for group in group_rows if isinstance(group, dict) and bool(group.get("complete"))
        ]
        expected_groups = int(spec["expected_groups"])
        expected_complete = int(spec["expected_complete_groups"])
        actual["groups"] = len(group_rows)
        actual["complete_groups"] = len(complete_groups)
        expected["groups"] = expected_groups
        expected["complete_groups"] = expected_complete
        if len(group_rows) != expected_groups:
            issues.append(
                f"group count mismatch: expected {expected_groups}, got {len(group_rows)}"
            )
        if len(complete_groups) != expected_complete:
            issues.append(
                "complete group count mismatch: "
                f"expected {expected_complete}, got {len(complete_groups)}"
            )
        if len(set(group_ids)) != len(group_ids):
            issues.append("group manifest contains duplicate group_id values")

    if "expected_subject_total" in spec:
        subject_counts = Counter(sample.metadata.get("subject") for sample in sample_rows)
        expected_subjects = int(spec["expected_subject_total"])
        expected_per_subject = int(spec["expected_per_subject"])
        actual["subjects"] = dict(sorted((str(k), v) for k, v in subject_counts.items()))
        expected["subjects"] = expected_subjects
        expected["per_subject"] = expected_per_subject
        if len(subject_counts) != expected_subjects:
            issues.append(
                f"subject count mismatch: expected {expected_subjects}, got {len(subject_counts)}"
            )
        bad_subjects = {
            str(k): v for k, v in subject_counts.items() if v != expected_per_subject
        }
        if bad_subjects:
            issues.append(f"subject sample counts must be {expected_per_subject}: {bad_subjects}")

    if "expected_sources" in spec:
        source_counts = Counter(sample.metadata.get("source") for sample in sample_rows)
        expected_sources = dict(spec["expected_sources"])
        actual["sources"] = dict(sorted((str(k), v) for k, v in source_counts.items()))
        expected["sources"] = expected_sources
        if dict(source_counts) != expected_sources:
            issues.append("source distribution does not match the canonical profile")
    if "dimension" in spec:
        dimension = str(spec["dimension"])
        bad_dimensions = sorted(
            {
                str(sample.metadata.get("dimension"))
                for sample in sample_rows
                if sample.metadata.get("dimension") != dimension
            }
        )
        actual["dimension"] = dimension if not bad_dimensions else bad_dimensions
        expected["dimension"] = dimension
        if bad_dimensions:
            issues.append(f"dimension mismatch: expected {dimension!r}, got {bad_dimensions!r}")
    if "expected_answer_kinds" in spec:
        kinds = Counter(
            str(sample.metadata.get("answer_kind", "")) for sample in sample_rows
        )
        expected_kinds = dict(spec["expected_answer_kinds"])
        actual["answer_kinds"] = dict(sorted(kinds.items()))
        expected["answer_kinds"] = expected_kinds
        if dict(kinds) != expected_kinds:
            issues.append("answer_kind distribution does not match the canonical profile")

    return {
        "profile_id": spec["profile_id"],
        "complete": not issues,
        "expected": expected,
        "actual": actual,
        "issues": issues,
    }
