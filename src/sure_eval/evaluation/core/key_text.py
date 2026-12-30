"""Key-text input parsing shared by scoring and sample-output code."""

from __future__ import annotations

from collections.abc import Iterator


def iter_key_text_rows(
    path: str,
    *,
    allow_legacy_whitespace: bool = False,
) -> Iterator[tuple[str, str]]:
    """Yield ``(key, text)`` in file order.

    Token routes require tab-separated input. WeNet v2 uses the same tab-only
    contract. Legacy whitespace parsing remains available only to explicit
    old-version callers through ``allow_legacy_whitespace=True``.
    """

    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = parse_key_text_line(
                line,
                allow_legacy_whitespace=allow_legacy_whitespace,
                line_number=line_number,
                path=path,
            )
            if row is not None:
                yield row


def parse_key_text_line(
    line: str,
    *,
    allow_legacy_whitespace: bool = False,
    line_number: int | None = None,
    path: str | None = None,
) -> tuple[str, str] | None:
    raw = line.rstrip("\r\n")
    if not raw.strip():
        return None
    if "\t" in raw:
        key, text = raw.split("\t", 1)
        key = key.strip()
        if not key:
            return None
        return key, text
    if not allow_legacy_whitespace:
        location = f"{path}:{line_number}" if path and line_number else "input"
        raise ValueError(
            f"ASR_KEY_FORMAT_UNSUPPORTED: tab-separated <key>\\t<text> required ({location})"
        )
    parts = raw.split(maxsplit=1)
    if not parts:
        return None
    key = parts[0].strip()
    if not key:
        return None
    text = parts[1] if len(parts) > 1 else ""
    return key, text


def validate_public_key_text_file(path: str) -> None:
    """Validate the public ASR key-text contract before normalization."""

    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            if "\t" not in raw:
                raise ValueError(
                    "ASR_KEY_FORMAT_UNSUPPORTED: expected <key><TAB><text> "
                    f"at {path}:{line_number}"
                )
            key, _text = raw.split("\t", 1)
            if not key.strip():
                raise ValueError(f"ASR_KEY_FORMAT_UNSUPPORTED: empty key at {path}:{line_number}")
