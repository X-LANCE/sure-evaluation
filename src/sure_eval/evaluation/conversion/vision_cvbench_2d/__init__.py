"""CV-Bench 2D conversion."""

__all__ = ["convert_cvbench_2d"]


def __getattr__(name: str):
    if name == "convert_cvbench_2d":
        from .convert import convert_cvbench_2d

        return convert_cvbench_2d
    raise AttributeError(name)
