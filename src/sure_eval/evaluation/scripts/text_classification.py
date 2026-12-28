"""Configured text_classification scoring routes."""

from functools import partial

from .text_routes import describe, execute

describe_pipeline = partial(describe, "text_classification", script_module=__name__)
run = partial(execute, "text_classification", script_module=__name__)
