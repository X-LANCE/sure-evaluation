"""Configured text_generation scoring routes."""

from functools import partial

from .text_routes import describe, execute

describe_pipeline = partial(describe, "text_generation", script_module=__name__)
run = partial(execute, "text_generation", script_module=__name__)
