"""ASR configured script route descriptors."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from sure_eval.evaluation.scripts.contracts import (
    call_route_executor,
    contract_from_manifest,
    describe_from_contracts,
    find_pipeline_route,
    find_task_route,
    load_task_manifest,
    load_task_routes,
    route_execution_metric,
    write_route_run_outputs,
)


def describe_pipeline(
    *, language: str | None = None, metric: str | None = None, pipeline_id: str | None = None
):
    manifest, manifest_path, routes_path, route, _executor_metric = _select_route(
        language=language, metric=metric, pipeline_id=pipeline_id
    )
    route_language = route.get("language") or language or "n/a"
    node_versions = _route_node_versions(route)
    return describe_from_contracts(
        task="ASR",
        pipeline_id=route["pipeline_id"],
        metric=route["metric"],
        language=route_language,
        node_ids=tuple(route["nodes"]),
        contracts=(contract_from_manifest(manifest, route["input_contract"]),),
        node_versions=node_versions,
        task_config_path=manifest_path,
        route_config_path=routes_path,
        computation_node_ids=tuple(route["nodes"]),
        execution_metrics=(str(route["metric"]),),
        script_module=__name__,
        executor=str(route.get("executor") or ""),
    )


def run(
    ref_file: str | None = None,
    hyp_file: str | None = None,
    *,
    output_dir: str,
    timing_jsonl: str | None = None,
    language: str | None = None,
    metric: str | None = None,
    pipeline_id: str | None = None,
):
    """Execute the configured ASR task route.

    Two input shapes exist under the ASR task:

    - text routes (cer/wer/mer) consume ``ref_file`` + ``hyp_file``;
    - the performance route (rtf) consumes a ``timing_jsonl`` sidecar only.

    ``output_dir`` is required by the script contract even though the in-process
    pipeline returns its report directly.
    """

    if not output_dir:
        raise ValueError("output_dir is required")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with _publish_lock(output_path):
        _recover_pending_transactions(output_path)
    description = describe_pipeline(language=language, metric=metric, pipeline_id=pipeline_id)
    _, _, _, route, executor_metric = _select_route(
        language=language, metric=metric, pipeline_id=pipeline_id
    )
    route_nodes = tuple(route.get("nodes") or ())
    scoring_version = str(route.get("scoring_version") or "v1")
    transaction_id = uuid.uuid4().hex

    with tempfile.TemporaryDirectory(prefix=".asr-staging-", dir=output_path) as staging:
        staging_path = Path(staging)
        sample_file = staging_path / "sample_scores.jsonl"
        with sample_file.open("w", encoding="utf-8") as sample_handle:
            if "scoring/streaming_rtf" in route_nodes:
                if not timing_jsonl:
                    raise ValueError(
                        "the rtf route requires --timing-jsonl (a model-produced timing sidecar); "
                        "ref_file/hyp_file are not inputs of this route"
                    )
                report = call_route_executor(
                    route,
                    timing_jsonl=timing_jsonl,
                    language=route.get("language") or language or "en",
                    metric=executor_metric,
                    sample_scores_output=sample_handle,
                )
            else:
                report = call_route_executor(
                    route,
                    ref_file=ref_file,
                    hyp_file=hyp_file,
                    language=route.get("language") or language or description.language,
                    metric=executor_metric,
                    scoring_version=scoring_version,
                    sample_scores_output=sample_handle,
                    **_executor_selectors_from_route(route),
                )
        status = str(report.details.get("sample_scores_status") or "not_requested")
        if status == "written" and sample_file.stat().st_size == 0:
            raise ValueError("sample_scores.jsonl is empty for a successful ASR run")
        if status != "written":
            sample_file.unlink(missing_ok=True)
        write_route_run_outputs(report=report, description=description, output_dir=staging_path)
        if status == "written":
            _validate_staged_sample_scores(staging_path, report, route_nodes)
        manifest = _build_manifest(
            staging_path,
            report,
            status,
            sample_file_exists=status == "written",
            transaction_id=transaction_id,
        )
        snapshot_dir = output_path / ".asr_transactions" / transaction_id
        snapshot_dir.mkdir(parents=True, exist_ok=False)
        for name in list(manifest["files"]) + ["asr_outputs.json"]:
            shutil.copy2(staging_path / name, snapshot_dir / name)
        with _publish_lock(output_path):
            _recover_pending_transactions(output_path)
            _publish_with_rollback(
                staging_path,
                output_path,
                manifest,
                transaction_id=transaction_id,
                snapshot_dir=snapshot_dir,
            )
        publish_meta = {
            "transaction_id": transaction_id,
            "snapshot_dir": str(snapshot_dir),
            "manifest_path": str(snapshot_dir / "asr_outputs.json"),
            "report_path": str(snapshot_dir / "report.json"),
            "pipeline_description_path": str(snapshot_dir / "pipeline_description.json"),
            "sample_scores_path": (
                str(snapshot_dir / "sample_scores.jsonl") if status == "written" else None
            ),
            "files": manifest["files"],
        }
        report = replace(
            report,
            details={**report.details, "asr_publish": publish_meta},
        )
    return report


def _validate_staged_sample_scores(
    staging_path: Path, report, route_nodes: tuple[str, ...]
) -> None:
    sample_path = staging_path / "sample_scores.jsonl"
    rows = []
    for line_number, line in enumerate(sample_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"sample_scores.jsonl has blank line at {line_number}")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"sample_scores.jsonl line {line_number} is not an object")
        rows.append(row)
    expected_count = report.details.get("sample_scores_count")
    if expected_count is not None and int(expected_count) != len(rows):
        raise ValueError(
            f"sample_scores.jsonl count mismatch: expected {expected_count}, got {len(rows)}"
        )
    if "scoring/streaming_rtf" in route_nodes:
        return
    totals = {"all": 0, "cor": 0, "sub": 0, "del": 0, "ins": 0}
    sentence_errors = 0
    for row in rows:
        details = row.get("details")
        if not isinstance(details, dict):
            raise ValueError("sample_scores row is missing details")
        counts = {}
        for name in totals:
            value = details.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"sample_scores row has invalid {name}")
            counts[name] = value
            totals[name] += value
        if counts["all"] != counts["cor"] + counts["sub"] + counts["del"]:
            raise ValueError("sample_scores row violates all=cor+sub+del")
        errors = counts["sub"] + counts["del"] + counts["ins"]
        sent_err = row.get("sentence_error")
        if not isinstance(sent_err, bool) or sent_err != (errors > 0):
            raise ValueError("sample_scores row has inconsistent sentence_error")
        sentence_errors += 1 if sent_err else 0
    top_scoring = report.details.get("scoring_result") or {}
    scoring = top_scoring
    if not isinstance(scoring, dict):
        return
    count_source = scoring
    if not all(isinstance(scoring.get(name), int) for name in totals):
        nested = scoring.get("mer_details")
        if isinstance(nested, dict):
            count_source = nested
            scoring = nested
    if all(isinstance(scoring.get(name), int) for name in totals):
        for name, value in totals.items():
            if scoring[name] != value:
                raise ValueError(
                    f"sample_scores aggregate {name} mismatch: {value} != {scoring[name]}"
                )
    derived = (report.details.get("derived_metrics") or {}).get("ser")
    if isinstance(derived, dict):
        if int(derived.get("sentence_errors", -1)) != sentence_errors:
            raise ValueError("sample_scores sentence_error count does not match SER")
        if int(derived.get("num_sentences", -1)) != len(rows):
            raise ValueError("sample_scores row count does not match SER num_sentences")
    num_sentences = top_scoring.get("num_sentences")
    if num_sentences is None and isinstance(scoring, dict):
        num_sentences = scoring.get("num_sentences")
    if num_sentences is not None and int(num_sentences) != len(rows):
        raise ValueError(
            f"sample_scores row count {len(rows)} != scoring_result.num_sentences {num_sentences} "
            f"for pipeline {report.pipeline_id}"
        )
    num_ref_utts = scoring.get("num_ref_utts")
    if num_ref_utts is None and isinstance(top_scoring, dict):
        num_ref_utts = top_scoring.get("num_ref_utts")
    if num_ref_utts is not None and int(num_ref_utts) != len(rows):
        raise ValueError(
            f"sample_scores row count {len(rows)} != scoring_result.num_ref_utts {num_ref_utts} "
            f"for pipeline {report.pipeline_id}"
        )


def _build_manifest(
    staging_path: Path, report, status: str, *, sample_file_exists: bool, transaction_id: str
) -> dict:
    names = ["report.json", "pipeline_description.json"]
    if sample_file_exists:
        names.append("sample_scores.jsonl")
    files = {}
    for name in names:
        path = staging_path / name
        if not path.is_file():
            raise FileNotFoundError(path)
        files[name] = {
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "schema": "sure.asr.outputs.v1",
        "status": "completed",
        "transaction_id": transaction_id,
        "pipeline_id": report.pipeline_id,
        "metric": report.metric,
        "sample_scores_status": status,
        "sample_scores_count": report.details.get("sample_scores_count"),
        "files": files,
    }
    (staging_path / "asr_outputs.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


@contextmanager
def _publish_lock(output_path: Path):
    try:
        import fcntl
    except ImportError:
        yield
        return
    descriptor = os.open(output_path, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _publish_with_rollback(
    staging_path: Path,
    output_path: Path,
    manifest: dict,
    *,
    transaction_id: str,
    snapshot_dir: Path,
) -> None:
    managed = [
        "report.json",
        "pipeline_description.json",
        "sample_scores.jsonl",
        "asr_outputs.json",
    ]
    backup_dir = snapshot_dir / ".backup"
    backup_dir.mkdir(exist_ok=True)
    existed: dict[str, bool] = {}
    for name in managed:
        target = output_path / name
        existed[name] = target.is_file()
        if target.is_file():
            shutil.copy2(target, backup_dir / name)
    transaction_path = snapshot_dir / "transaction.json"
    _write_text_atomic(
        transaction_path,
        json.dumps(
            {
                "state": "prepared",
                "transaction_id": transaction_id,
                "existed": existed,
                "files": manifest["files"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    try:
        _write_text_atomic(
            output_path / "asr_outputs.json",
            json.dumps(
                {
                    "schema": "sure.asr.outputs.v1",
                    "status": "in_progress",
                    "transaction_id": transaction_id,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        for name in ("report.json", "pipeline_description.json"):
            (staging_path / name).replace(output_path / name)
        if manifest.get("sample_scores_status") == "written":
            (staging_path / "sample_scores.jsonl").replace(output_path / "sample_scores.jsonl")
        elif (output_path / "sample_scores.jsonl").is_file():
            (output_path / "sample_scores.jsonl").unlink()
        (staging_path / "asr_outputs.json").replace(output_path / "asr_outputs.json")
    except BaseException:
        for name in managed:
            target = output_path / name
            backup = backup_dir / name
            if existed.get(name) and backup.is_file():
                shutil.copy2(backup, target)
            elif not existed.get(name) and target.is_file():
                target.unlink(missing_ok=True)
        shutil.rmtree(snapshot_dir, ignore_errors=True)
        raise
    _write_text_atomic(
        transaction_path,
        json.dumps(
            {
                "state": "completed",
                "transaction_id": transaction_id,
                "existed": existed,
                "files": manifest["files"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    shutil.rmtree(backup_dir, ignore_errors=True)


def _manifest_files_match(output_path: Path, files: object) -> bool:
    if not isinstance(files, dict):
        return False
    for name, expected in files.items():
        if not isinstance(expected, dict):
            return False
        path = output_path / name
        if not path.is_file():
            return False
        if path.stat().st_size != expected.get("size_bytes"):
            return False
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get("sha256"):
            return False
    return True


def _root_manifest_committed(output_path: Path, data: dict) -> bool:
    manifest_path = output_path / "asr_outputs.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if manifest.get("transaction_id") != data.get("transaction_id"):
        return False
    if manifest.get("status") not in (None, "completed"):
        return False
    expected = data.get("files") if isinstance(data.get("files"), dict) else manifest.get("files")
    return _manifest_files_match(output_path, expected)


def _mark_in_progress(output_path: Path, transaction_id: str) -> None:
    _write_text_atomic(
        output_path / "asr_outputs.json",
        json.dumps(
            {
                "schema": "sure.asr.outputs.v1",
                "status": "in_progress",
                "transaction_id": transaction_id,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )


def _recover_pending_transactions(output_path: Path) -> None:
    root = output_path / ".asr_transactions"
    if not root.is_dir():
        return
    for transaction_dir in sorted(root.iterdir()):
        transaction_path = transaction_dir / "transaction.json"
        if not transaction_path.is_file():
            continue
        try:
            data = json.loads(transaction_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("state") != "prepared":
            continue
        transaction_id = str(data.get("transaction_id") or transaction_dir.name)
        if _root_manifest_committed(output_path, data):
            _write_text_atomic(
                transaction_path,
                json.dumps({**data, "state": "completed"}, ensure_ascii=False, indent=2)
                + "\n",
            )
            shutil.rmtree(transaction_dir / ".backup", ignore_errors=True)
            continue
        # The pending transaction is not a verified commit. Invalidate any
        # completed marker before touching files so an interruption mid-restore
        # cannot expose a mixed result as completed.
        _mark_in_progress(output_path, transaction_id)
        existed = data.get("existed") if isinstance(data.get("existed"), dict) else {}
        backup_dir = transaction_dir / ".backup"
        for name in (
            "report.json",
            "pipeline_description.json",
            "sample_scores.jsonl",
            "asr_outputs.json",
        ):
            target = output_path / name
            backup = backup_dir / name
            if existed.get(name) and backup.is_file():
                shutil.copy2(backup, target)
            elif not existed.get(name) and target.is_file():
                target.unlink(missing_ok=True)
        shutil.rmtree(transaction_dir, ignore_errors=True)

def _select_route(
    *, language: str | None = None, metric: str | None = None, pipeline_id: str | None = None
):
    manifest, manifest_path = load_task_manifest("asr")
    routes, routes_path = load_task_routes("asr")
    if pipeline_id:
        route = find_pipeline_route(routes, pipeline_id=pipeline_id, language=language)
        return manifest, manifest_path, routes_path, route, route_execution_metric(route)
    route_language = language or "zh"
    normalized_metric = _normalize_metric(
        language=route_language, metric=metric or _default_metric(manifest, route_language)
    )
    route = find_task_route(routes, language=route_language, metric=normalized_metric)
    return (
        manifest,
        manifest_path,
        routes_path,
        route,
        route_execution_metric(route) or normalized_metric,
    )


def _default_metric(manifest: dict, language: str) -> str:
    try:
        return manifest["default_metrics"][language]
    except KeyError as exc:
        raise ValueError(f"Unsupported ASR language: {language}") from exc


def _normalize_metric(*, language: str, metric: str) -> str:
    normalized = metric.lower()
    if language == "zh" and normalized == "wer":
        return "cer"
    if language == "cs" and normalized in {"wer", "cer"}:
        return "mer"
    return normalized


def _route_node_versions(route: dict) -> dict[str, str]:
    version = str(route.get("scoring_version") or "v1")
    if version == "v1":
        return {}
    return {
        node_id: version
        for node_id in route.get("nodes") or ()
        if node_id in {"scoring/wenet_cer", "scoring/wenet_mer", "scoring/wenet_wer"}
    }


def _executor_selectors_from_route(route: dict) -> dict[str, str]:
    selectors: dict[str, str] = {}
    for node_id in route.get("nodes") or ():
        if node_id == "normalization/wetext_norm":
            selectors["normalizer"] = (
                f"wetext:{_wetext_profile_from_pipeline_id(route['pipeline_id'])}"
            )
        elif node_id == "normalization/giga_norm":
            selectors["normalizer"] = f"giga:{_giga_profile_from_pipeline_id(route['pipeline_id'])}"
        elif node_id == "normalization/whisper_norm":
            selectors["normalizer"] = "whisper"
        elif node_id == "normalization/aispeech_norm":
            if not _is_codeswitch_wenet_route(route):
                selectors["normalizer"] = "aispeech"
        elif node_id == "normalization/canonical_itn":
            selectors["normalizer"] = "canonical"
        elif node_id == "normalization/punctuation_strip_norm":
            selectors["normalizer"] = "punctuation_strip"
        elif node_id == "normalization/nemo_norm":
            selectors["normalizer"] = "nemo:ar_tn"
        elif node_id == "normalization/xnorm":
            selectors["normalizer"] = f"xnorm:{route.get('language')}"
        elif node_id == "normalization/etc_canonicalization":
            selectors["normalizer"] = f"etc:{route.get('language')}"
        elif node_id in {"scoring/wenet_cer", "scoring/wenet_wer", "scoring/wenet_mer"}:
            selectors["scorer"] = "wenet"
        elif node_id == "scoring/token_cer":
            selectors["scorer"] = "token"
        elif node_id == "scoring/token_mer":
            selectors["scorer"] = "token_mer"
        elif node_id == "scoring/sctk_sclite":
            selectors["scorer"] = "sctk_sclite"
    return selectors


def _is_codeswitch_wenet_route(route: dict) -> bool:
    return (
        route.get("language") == "cs"
        and route.get("metric") == "mer"
        and not route.get("internal_executor_metric")
    )


def _wetext_profile_from_pipeline_id(pipeline_id: str) -> str:
    for component in str(pipeline_id).split(".")[3:]:
        if component.startswith("wetext_norm_"):
            profile = re.sub(r"_v[0-9]+$", "", component.removeprefix("wetext_norm_"))
            if profile:
                return profile
    raise ValueError(f"Cannot infer wetext_norm profile from pipeline_id={pipeline_id!r}")


def _giga_profile_from_pipeline_id(pipeline_id: str) -> str:
    for component in str(pipeline_id).split(".")[3:]:
        if component.startswith("giga_norm_"):
            profile = re.sub(r"_v[0-9]+$", "", component.removeprefix("giga_norm_"))
            if profile:
                return profile.upper()
    raise ValueError(f"Cannot infer giga_norm profile from pipeline_id={pipeline_id!r}")
