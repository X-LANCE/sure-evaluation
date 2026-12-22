"""DocVQA validation conversion."""

__all__ = ["convert_docvqa"]


def __getattr__(name: str):
    if name == "convert_docvqa":
        from .convert import convert_docvqa

        return convert_docvqa
    raise AttributeError(name)
