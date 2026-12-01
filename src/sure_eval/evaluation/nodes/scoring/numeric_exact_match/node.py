"""Strict final-line numeric exact match for GSM8K generation."""

import json
import re
from decimal import Decimal
from pathlib import Path

NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"


def normalize(value):
    match = re.fullmatch(NUMBER, value.strip())
    return Decimal(match.group().replace(",", "")) if match else None


def read_rows(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["instance_id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"Invalid or duplicate instance ID: {key}")
            rows[key] = row
    return rows


def score(ref_file, hyp_file):
    refs, hyps = read_rows(ref_file), read_rows(hyp_file)
    if not refs or refs.keys() != hyps.keys():
        raise ValueError("Reference and prediction ID sets must match and be nonempty")
    items = []
    for key, ref in refs.items():
        gold = normalize(ref["answer"])
        if gold is None:
            raise ValueError(f"Invalid gold number: {key}")
        hyp = hyps[key]
        result = None
        if hyp["status"] == "ok":
            raw = hyp["prediction"]["text"]
            text = raw.rsplit("</think>", 1)[-1].strip()
            if hyp.get("protocol") == "reasoning_v1" and "</think>" not in raw:
                text = ""
            line = text.splitlines()[-1].strip() if text else ""
            result = normalize(line.removeprefix("####").strip())
        elif hyp["status"] != "error":
            raise ValueError(f"Unknown prediction status: {key}")
        items.append({"instance_id": key, "gold": str(gold), "extracted": str(result) if result is not None else None,
                      "correct": result == gold})
    return items
