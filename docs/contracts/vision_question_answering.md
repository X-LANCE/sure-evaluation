# Vision Question Answering Contract

This document defines the shared input/output contract for the nine visual
benchmark tasks. VQA (visual question answering) names their common task family
and data contract. Each benchmark has its own scoring task, pipeline, and
metric; there is no standalone `vqa` scoring route.

The conversion manifests use `task: vqa` as family metadata. This field does
not select a scoring route. Use the concrete task names below with
`sure-eval metric routes <task> --json`, then describe and run an exact pipeline.
The shared implementation lives in `vision_samples.py` (sample loading,
validation, and prediction alignment) and `vision_answers.py` (answer
extraction and comparison helpers). Benchmark-specific nodes implement their
own scoring rules.

## Sample manifest

The canonical sample file is UTF-8 JSONL. Every row is one benchmark sample:

```json
{
  "sample_id": "mmmu-Accounting-validation_1",
  "dataset": "MMMU",
  "split": "validation",
  "question": "...",
  "images": [
    {"path": "images/mmmu/Accounting/validation_1_image_1.png", "role": "image_1"}
  ],
  "choices": ["$6", "$7", "$8", "$9"],
  "answer": "B",
  "task_type": "multiple_choice",
  "prompt": "",
  "metadata": {
    "benchmark_family": "Knowledge",
    "subject": "Accounting"
  }
}
```

Required fields are `sample_id`, `dataset`, `split`, `question`, `images`, and
`task_type`. `answer` is required for an evaluation manifest. `choices` is
required for `multiple_choice`; it is absent for `free_form` and `numeric`
rows. The `images` list is ordered, so multi-image datasets such as MMMU keep
the meaning of `<image 1>`, `<image 2>`, and so on.

Image paths may be absolute or relative to the manifest. The loader resolves
relative paths and checks that every image exists. Dataset converters should
keep raw Parquet files immutable and write materialized images and manifests
outside git.

Supported `task_type` values are `yes_no`, `multiple_choice`, `free_form`, and
`numeric`. Dataset-specific answer semantics belong to normalization and
scoring nodes, not to this loader.

## Common answer processing

[`sure_eval.evaluation.vision_answers`](../../src/sure_eval/evaluation/vision_answers.py)
provides the shared extraction layer used by visual scoring nodes. It handles
option letters and option text, Yes/No tokens, numeric values, and free-form
text. `score_vision_response` returns a structured result with the extracted
answer, validity, ambiguity, and comparison reason. Numeric scorers can pass
absolute or relative tolerances; multi-reference datasets read
`metadata.reference_answers` and apply their dataset-specific metric on top.

Multiple-choice responses identifying different candidate answers are ambiguous
and score as incorrect even if one candidate is correct. Repeating the same
option is unambiguous. Matching duplicate option texts can retain multiple
equivalent indices without being marked ambiguous.

## Model output

Model adapters emit a separate JSONL file:

```json
{
  "sample_id": "mmmu-Accounting-validation_1",
  "response": "The answer is B.",
  "model_id": "Qwen3-VL-8B-Instruct",
  "finish_reason": "stop",
  "latency_ms": 842.0,
  "metadata": {}
}
```

`response` is the raw model text. Answer extraction, invalid-response handling,
and correctness are computed by SURE. Each prediction ID must occur exactly
once and the prediction IDs must match the sample IDs exactly.

## Current dataset profiles

The first profile set covers MME `test`, MMBench `en/dev`, MMMU `validation`
for all 30 subjects, MathVista `testmini`, OCRBench `test`, DocVQA
`DocVQA/validation`, ChartQA `test`, and CV-Bench as separate 2D and 3D
profiles.

The concrete scoring routes currently available are:

| Dataset | CLI task | Metric | Pipeline ID |
| --- | --- | --- | --- |
| MME `test` | `mme` | `acc`, `acc_plus` | `mme.any.acc.mme_accuracy_v1`, `mme.any.acc_plus.mme_accuracy_v1` |
| MMBench `en/dev` | `mmbench` | `circular_accuracy` | `mmbench.any.circular_accuracy.mmbench_circular_v1` |
| MMMU `validation` | `mmmu` | `accuracy` | `mmmu.any.accuracy.mmmu_accuracy_v1` |
| MathVista `testmini` | `mathvista` | `accuracy` | `mathvista.any.accuracy.mathvista_accuracy_v1` |
| CV-Bench 2D | `cvbench_2d` | `accuracy` | `cvbench_2d.any.accuracy.cvbench_accuracy_v1` |
| CV-Bench 3D | `cvbench_3d` | `accuracy` | `cvbench_3d.any.accuracy.cvbench_accuracy_v1` |
| OCRBench `test` | `ocrbench` | `ocrbench_score` | `ocrbench.any.ocrbench_score.ocrbench_score_v1` |
| DocVQA `DocVQA/validation` | `docvqa` | `anls` | `docvqa.any.anls.docvqa_anls_v1` |
| ChartQA `test` | `chartqa` | `relaxed_accuracy` | `chartqa.any.relaxed_accuracy.chartqa_relaxed_v1` |
