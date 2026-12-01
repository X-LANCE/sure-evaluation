# ChartQA test conversion

Converts the 2,500-row ChartQA `test` split into the canonical vision sample
manifest. Numeric answers use `numeric`; text and Yes/No answers use
`free_form`. The source `human_test`/`augmented_test` type and parsed numeric
value are retained for Relaxed Accuracy scoring.
