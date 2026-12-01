"""Convert CV-Bench 2D test data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

from sure_eval.evaluation.conversion.vision_common import convert_cvbench


CONVERSION_ID = "conversion/vision_cvbench_2d"


def convert_cvbench_2d(
    *, input_files: Iterable[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    return convert_cvbench(
        input_files=input_files,
        output_dir=output_dir,
        dimension="2D",
        conversion_id=CONVERSION_ID,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    convert_cvbench_2d(input_files=args.input, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
