"""Select and execute a declared text route by metric or exact pipeline ID."""

from .contracts import (
    call_route_executor, contract_from_manifest, describe_from_contracts,
    find_pipeline_route, find_task_route, load_task_manifest, load_task_routes,
    write_route_run_outputs,
)


def describe(task, *, script_module, metric=None, pipeline_id=None):
    manifest, manifest_path = load_task_manifest(task)
    routes, routes_path = load_task_routes(task)
    if pipeline_id:
        route = find_pipeline_route(routes, pipeline_id=pipeline_id)
        if metric and route["metric"] != metric:
            raise ValueError(f"Metric {metric} differs from pipeline {pipeline_id}")
    else:
        route = find_task_route(routes, metric=metric or manifest["default_metric"], task_alias=task)
    return describe_from_contracts(
        task=task, pipeline_id=route["pipeline_id"], metric=route["metric"], language="n/a",
        node_ids=tuple(route["nodes"]), computation_node_ids=tuple(route["nodes"]),
        contracts=(contract_from_manifest(manifest, route["input_contract"]),),
        task_config_path=manifest_path, route_config_path=routes_path,
        execution_metrics=(route["metric"],), script_module=script_module, executor=route["executor"],
    )


def execute(task, ref_file, hyp_file, *, output_dir, script_module, metric=None, pipeline_id=None):
    description = describe(task, script_module=script_module, metric=metric, pipeline_id=pipeline_id)
    routes, _ = load_task_routes(task)
    route = find_pipeline_route(routes, pipeline_id=description.pipeline_id)
    selectors = {"profile": route["profile"]} if "profile" in route else {}
    report = call_route_executor(route, ref_file=ref_file, hyp_file=hyp_file, **selectors)
    return write_route_run_outputs(report=report, description=description, output_dir=output_dir)
