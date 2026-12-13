"""Shared execution for explicitly selected LongBench dataset profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sure_eval.evaluation.core.types import (
    EvaluationFiles, EvaluationReport, MetricInputContract, PipelineNodeResult,
)
from sure_eval.evaluation.pipeline_identity import build_atomic_pipeline_id, node_component

SOURCE_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"


def _read_rows(path: str) -> tuple[dict[str, dict], str]:
    data = Path(path).read_bytes()
    rows = {}
    # JSONL records end at LF, not at Unicode separators inside JSON strings.
    for line_no, line in enumerate(data.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: row must be an object")
        key = row.get("instance_id")
        if not isinstance(key, str) or not key.strip() or key in rows:
            raise ValueError(f"{path}:{line_no}: invalid or duplicate instance_id")
        rows[key] = row
    return rows, hashlib.sha256(data).hexdigest()


def evaluate_longbench_files(
    ref_file: str, hyp_file: str, *, task: str, node_id: str, metric: str,
    profile: str, profiles: tuple[str, ...], scorer,
) -> EvaluationReport:
    if profile not in profiles:
        raise ValueError(f"Unsupported LongBench profile for {task}: {profile}")
    refs, ref_sha = _read_rows(ref_file)
    hyps, hyp_sha = _read_rows(hyp_file)
    if not refs or refs.keys() != hyps.keys():
        raise ValueError("Reference and prediction ID sets must match and be nonempty")
    items = []
    classes = None
    for key, ref in refs.items():
        row = hyps[key]
        if row.get("status") not in {"ok", "error"}:
            raise ValueError(f"Unknown prediction status: {key}")
        # The benchmark expects raw responses. Reasoning extraction and whitespace
        # stripping would silently change first-line and official scoring behavior.
        if row.get("protocol", "raw_v1") != "raw_v1":
            raise ValueError(f"LongBench profiles require raw_v1 predictions: {key}")
        if row["status"] == "ok":
            prediction = row.get("prediction")
            if not isinstance(prediction, dict) or not isinstance(prediction.get("text"), str):
                raise ValueError(f"prediction.text must be a string: {key}")
            text = prediction["text"]
        else:
            text = ""
        # Reject an accidentally mixed dataset file rather than silently using
        # one dataset's preprocessing for another's predictions.
        for record in (ref, row):
            if "dataset" in record and record["dataset"] != profile:
                raise ValueError(f"dataset differs from selected profile {profile}: {key}")
        if node_id == "scoring/longbench_classification":
            current_classes = ref.get("all_classes")
            if classes is None:
                classes = current_classes
            elif current_classes != classes:
                raise ValueError("all_classes must be consistent across the dataset")
        item = scorer(ref, text, profile=profile)
        items.append({"instance_id": key, "status": row["status"], **item})

    score = sum(item["score"] for item in items) / len(items)
    contract = MetricInputContract(
        metric_id=node_id, required_roles=("ref", "hyp"), row_format="longbench_jsonl",
        alignment_key="instance_id", aggregation="mean_max_reference_score",
        purpose=f"LongBench_{profile}",
    )
    component = node_component(node_id, profile=profile, version="v1")
    metadata = {
        "benchmark": "LongBench", "profile": profile, "score_scale": "0-1",
        "official_score": round(100 * score, 2), "source_revision": SOURCE_REVISION,
        "prediction_protocol": "raw_v1", "total": len(items),
        "input_sha256": {"ref": ref_sha, "hyp": hyp_sha},
    }
    if node_id == "scoring/longbench_rouge_l":
        metadata["scorer_package"] = "rouge==1.0.1"
    return EvaluationReport(
        task=task, language="n/a", metric=metric, score=score,
        pipeline_id=build_atomic_pipeline_id(task, "any", metric, (component,)),
        computation_node_ids=(node_id,),
        pipeline_trace=(PipelineNodeResult("scoring", node_id, "v1", details=metadata),),
        input_contract=contract,
        input_files=EvaluationFiles.from_ref_hyp(str(ref_file), str(hyp_file)),
        details={**metadata, "items": items},
    )
