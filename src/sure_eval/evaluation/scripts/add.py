"""Configured script adapter for audio deepfake detection."""

from __future__ import annotations

from sure_eval.evaluation.scripts.contracts import (
    call_route_executor,
    contract_from_manifest,
    describe_from_contracts,
    find_metric_route,
    find_pipeline_route,
    load_task_manifest,
    load_task_routes,
    write_route_run_outputs,
)


def describe_pipeline(*, metric: str | None = None, pipeline_id: str | None = None):
    description, _ = _select_route(metric=metric, pipeline_id=pipeline_id)
    return description


def run(
    reference_jsonl: str,
    sample_output: str,
    *,
    output_dir: str,
    metric: str | None = None,
    pipeline_id: str | None = None,
    min_dcf: dict[str, float | bool] | None = None,
    asv_scores: str | None = None,
):
    if not output_dir:
        raise ValueError("output_dir is required")
    description, route = _select_route(metric=metric, pipeline_id=pipeline_id)
    report = call_route_executor(
        route,
        reference_jsonl=reference_jsonl,
        sample_output=sample_output,
        metric=route["metric"],
        min_dcf=min_dcf,
        asv_scores=asv_scores,
    )
    return write_route_run_outputs(report=report, description=description, output_dir=output_dir)


def _select_route(*, metric: str | None, pipeline_id: str | None):
    manifest, manifest_path = load_task_manifest("add")
    routes, routes_path = load_task_routes("add")
    if pipeline_id:
        route = find_pipeline_route(routes, pipeline_id=pipeline_id)
        if metric is not None and route["metric"] != metric:
            raise ValueError(f"ADD pipeline {pipeline_id!r} does not report {metric!r}")
    else:
        route = find_metric_route(routes, metric=metric or manifest["default_metric"])
    description = describe_from_contracts(
        task="ADD",
        pipeline_id=route["pipeline_id"],
        metric=route["metric"],
        language="n/a",
        node_ids=tuple(route["nodes"]),
        contracts=(contract_from_manifest(manifest, route["input_contract"]),),
        task_config_path=manifest_path,
        route_config_path=routes_path,
        computation_node_ids=tuple(route["nodes"]),
        execution_metrics=(route["metric"],),
        script_module=__name__,
        executor=route["executor"],
    )
    return description, route
