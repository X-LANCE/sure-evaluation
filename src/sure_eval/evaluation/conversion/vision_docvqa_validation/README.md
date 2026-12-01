# DocVQA validation conversion

Converts all six `DocVQA/validation` Parquet shards into the canonical vision
sample manifest. Each row is an open-ended document question. The first answer
is exposed as `answer`, while every accepted answer is preserved in
`metadata.reference_answers` for ANLS scoring.
