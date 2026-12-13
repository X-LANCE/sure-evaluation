"""Configured text_qa scoring routes."""

from functools import partial

from .text_routes import describe, execute

describe_pipeline = partial(describe, "text_qa", script_module=__name__)
run = partial(execute, "text_qa", script_module=__name__)
