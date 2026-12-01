# multiple_choice_accuracy

## Purpose

Score C-Eval and MMLU-Pro responses.

## Task Scenarios

Selected by `text_generation.any.multiple_choice_accuracy.multiple_choice_accuracy_v1`.

## Input

UTF-8 JSONL references and hypotheses aligned by unique `instance_id`. An allowed-letter string in `choices` and one gold letter in `answer`.

## Output

Strict and formatted extractions, correctness and number of formatted responses parsed. Higher scores are better.

## Versioned Computation

`scoring/multiple_choice_accuracy` v1. Compare a single uppercase final-line letter with the gold option. Also compute formatted accuracy after stripping supported answer prefixes and Markdown or LaTeX wrappers. Both accuracies use all questions as their denominator.

## Runtime and Assets

Runs in the scoring interpreter using the Python standard library.

## Source and References

[Task guide](../../../../../../docs/tasks/text_generation.md) and [node implementation](node.py).

## Limitations

Multiple candidate letters or explanations on the final line can prevent extraction.
