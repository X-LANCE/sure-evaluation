"""MMMU validation conversion."""

__all__ = ["convert_mmmu"]


def __getattr__(name: str):
    if name == "convert_mmmu":
        from .convert import convert_mmmu

        return convert_mmmu
    raise AttributeError(name)
