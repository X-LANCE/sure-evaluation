"""Dependency-light helpers shared by vision dataset conversion profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


class ConversionError(ValueError):
    """Raised when a source dataset violates a conversion profile contract."""


def iter_parquet_rows(paths: Iterable[str | Path]) -> Iterator[tuple[Path, int, dict[str, Any]]]:
    """Yield rows from Parquet files without importing PyArrow at module import."""

    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - exercised in user environments
        raise ConversionError(
            "vision conversions require pyarrow; install the repository's datasets extra"
        ) from exc
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise ConversionError(f"source Parquet file not found: {path}")
        table = parquet.read_table(path)
        for row_index, row in enumerate(table.to_pylist()):
            if not isinstance(row, dict):
                raise ConversionError(f"{path}: row {row_index} is not an object")
            yield path, row_index, row


class ImageStore:
    """Materialize embedded image bytes once, addressed by their SHA256."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.image_dir = self.output_dir / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self._seen: dict[str, str] = {}
        self._references = 0

    def store(self, image: Any, *, label: str) -> str:
        if not isinstance(image, dict):
            raise ConversionError(f"{label}: image must be an embedded image object")
        data = image.get("bytes")
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ConversionError(f"{label}: image bytes are missing")
        payload = bytes(data)
        self._references += 1
        digest = hashlib.sha256(payload).hexdigest()
        extension = _image_extension(payload, label)
        relative = f"images/{digest}{extension}"
        output = self.output_dir / relative
        if digest not in self._seen:
            output.write_bytes(payload)
            self._seen[digest] = relative
        return self._seen[digest]

    @property
    def image_count(self) -> int:
        return len(self._seen)

    @property
    def reference_count(self) -> int:
        return self._references


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def source_report(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    result = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        result.append(
            {
                "path": str(path),
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return result


def write_report(path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _image_extension(data: bytes, label: str) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    raise ConversionError(f"{label}: unsupported image byte signature")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
