"""MME test split conversion."""

__all__ = ["convert_mme"]


def __getattr__(name: str):
    if name == "convert_mme":
        from .convert import convert_mme

        return convert_mme
    raise AttributeError(name)
