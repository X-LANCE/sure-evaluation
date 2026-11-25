"""ChartQA test conversion."""

__all__ = ["convert_chartqa"]


def __getattr__(name: str):
    if name == "convert_chartqa":
        from .convert import convert_chartqa

        return convert_chartqa
    raise AttributeError(name)
