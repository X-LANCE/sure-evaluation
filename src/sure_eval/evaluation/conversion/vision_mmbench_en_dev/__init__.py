"""MMBench English dev conversion."""

__all__ = ["convert_mmbench"]


def __getattr__(name: str):
    if name == "convert_mmbench":
        from .convert import convert_mmbench

        return convert_mmbench
    raise AttributeError(name)
