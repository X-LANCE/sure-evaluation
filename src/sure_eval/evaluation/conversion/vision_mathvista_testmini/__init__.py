"""MathVista testmini conversion."""

__all__ = ["convert_mathvista"]


def __getattr__(name: str):
    if name == "convert_mathvista":
        from .convert import convert_mathvista

        return convert_mathvista
    raise AttributeError(name)
