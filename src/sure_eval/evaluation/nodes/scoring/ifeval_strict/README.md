# ifeval_strict

## Purpose

Score IFEval responses.

## Task Scenarios

Selected by `text_generation.any.ifeval_strict.ifeval_strict_v1`.

## Input

UTF-8 JSONL references and hypotheses aligned by unique `instance_id`. The official fields `key`, `prompt`, `instruction_id_list` and `kwargs`.

## Output

Per-instruction flags, prompt-level loose accuracy and instruction-level strict and loose accuracy. Higher scores are better.

## Versioned Computation

`scoring/ifeval_strict` v1. Apply the pinned Google strict and loose instruction checks. The primary score is the fraction of prompts satisfying every constraint under the strict check. In report order the pinned instruction builders share a report-local random stream initialized with seed 0. The report records this scope and seed. Shuffling the reference file can change results on randomly parameterized constraints.

## Runtime and Assets

Run the pinned Google evaluator in the scoring interpreter. See the [IFEval setup](../../../../../../docs/tasks/text_generation.md#ifeval-runtime).

## Source and References

[Task guide](../../../../../../docs/tasks/text_generation.md) and [node implementation](node.py).

## Limitations

Sentence and language constraints depend on the installed evaluator, language detector and NLTK data.
