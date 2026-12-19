"""MMBench configured script route descriptors."""

from __future__ import annotations

from sure_eval.evaluation.scripts.contracts import (
    call_route_executor,
    contract_from_manifest,
    describe_from_contracts,
    find_pipeline_route,
    find_task_route,
    load_task_manifest,
    load_task_routes,
    write_route_run_outputs,
)


def describe_pipeline(*, metric: str = "circular_accuracy", pipeline_id: str | None = None):
    manifest, manifest_path, routes_path, route = _select_route(
        metric=metric, pipeline_id=pipeline_id
    )
    return describe_from_contracts(
        task="MMBench",
        pipeline_id=route["pipeline_id"],
        metric=route["metric"],
        language="n/a",
        node_ids=tuple(route["nodes"]),
        contracts=(contract_from_manifest(manifest, route["input_contract"]),),
        task_config_path=manifest_path,
        route_config_path=routes_path,
        computation_node_ids=tuple(route.get("computation_nodes") or route["nodes"]),
        execution_metrics=(route["metric"],),
        script_module=__name__,
        executor=str(route.get("executor") or ""),
    )


def run(
    *,
    samples_jsonl: str,
    predictions_jsonl: str,
    groups_jsonl: str,
    output_dir: str,
    metric: str = "circular_accuracy",
    require_complete_profile: bool = False,
    pipeline_id: str | None = None,
):
    if not output_dir:
        raise ValueError("output_dir is required")
    manifest, manifest_path, routes_path, route = _select_route(
        metric=metric, pipeline_id=pipeline_id
    )
    description = describe_from_contracts(
        task="MMBench",
        pipeline_id=route["pipeline_id"],
        metric=route["metric"],
        language="n/a",
        node_ids=tuple(route["nodes"]),
        contracts=(contract_from_manifest(manifest, route["input_contract"]),),
        task_config_path=manifest_path,
        route_config_path=routes_path,
        computation_node_ids=tuple(route.get("computation_nodes") or route["nodes"]),
        execution_metrics=(route["metric"],),
        script_module=__name__,
        executor=str(route.get("executor") or ""),
    )
    report = call_route_executor(
        route,
        samples_jsonl=samples_jsonl,
        predictions_jsonl=predictions_jsonl,
        groups_jsonl=groups_jsonl,
        metric=route["metric"],
        require_complete_profile=require_complete_profile,
    )
    return write_route_run_outputs(report=report, description=description, output_dir=output_dir)


def _select_route(*, metric: str = "circular_accuracy", pipeline_id: str | None = None):
    manifest, manifest_path = load_task_manifest("mmbench")
    routes, routes_path = load_task_routes("mmbench")
    route = (
        find_pipeline_route(routes, pipeline_id=pipeline_id)
        if pipeline_id
        else find_task_route(routes, metric=metric.lower())
    )
    return manifest, manifest_path, routes_path, route
