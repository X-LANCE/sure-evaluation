"""CV-Bench 3D conversion."""

__all__ = ["convert_cvbench_3d"]


def __getattr__(name: str):
    if name == "convert_cvbench_3d":
        from .convert import convert_cvbench_3d

        return convert_cvbench_3d
    raise AttributeError(name)
