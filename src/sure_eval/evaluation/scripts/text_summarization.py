"""Configured text summarization scoring route."""

from functools import partial

from .text_routes import describe, execute

describe_pipeline = partial(describe, "text_summarization", script_module=__name__)
run = partial(execute, "text_summarization", script_module=__name__)
