"""OCRBench test conversion."""

__all__ = ["convert_ocrbench"]


def __getattr__(name: str):
    if name == "convert_ocrbench":
        from .convert import convert_ocrbench

        return convert_ocrbench
    raise AttributeError(name)
