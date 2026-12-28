# numeric_exact_match

## Purpose

Score GSM8K responses.

## Task Scenarios

Selected by `text_generation.any.numeric_exact_match.numeric_exact_match_v1`.

## Input

UTF-8 JSONL references and hypotheses aligned by unique `instance_id`. A decimal string in `answer`.

## Output

Per-item gold and extracted numbers and correctness. Higher scores are better.

## Versioned Computation

`scoring/numeric_exact_match` v1. Parse the final nonempty line, remove an optional `####` prefix and compare decimal values exactly. Thousands separators and trailing zeros are supported.

## Runtime and Assets

Runs in the scoring interpreter using the Python standard library.

## Source and References

[Task guide](../../../../../../docs/tasks/text_generation.md) and [node implementation](node.py).

## Limitations

Expressions such as `2+2=4` on the final line receive zero credit.
