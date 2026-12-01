# paragraph_retrieval

## Purpose

Score LongBench passage_retrieval_en responses.

## Task Scenarios

Selected by `text_generation.any.paragraph_retrieval.paragraph_retrieval_v1`.

## Input

UTF-8 JSONL references and hypotheses aligned by unique `instance_id`. One or more `answers` of the form `Paragraph N`.

## Output

Mentioned numbers, target paragraph numbers and per-item credit. Higher scores are better.

## Versioned Computation

`scoring/paragraph_retrieval` v1. Extract digit sequences from the response. For each gold paragraph, divide the number of matches by the total number of extracted numbers and take the maximum.

## Runtime and Assets

Runs in the scoring interpreter using the Python standard library.

## Source and References

[Task guide](../../../../../../docs/tasks/text_generation.md) and [node implementation](node.py).

## Limitations

Extra numbers in the response can reduce credit.
