# OCRBench test conversion

Converts the 1,000-row OCRBench `test` split into the canonical vision sample
manifest. OCRBench is open-ended across its text recognition, document VQA,
key information extraction, and scene text VQA subsets. The first reference
is exposed as the canonical `answer`; all references remain in
`metadata.reference_answers` for the dataset's multi-reference score.
