# Text summarization

The default `rouge_l` route remains SURE's local token protocol. Separate exact
pipeline IDs select the LongBench Multi-News, GovReport and SAMSum profiles,
which require the optional `longbench` dependency. Input roles are `ref` and
`hyp`, keyed by `instance_id`. See the
[task guide](../../../../../docs/tasks/text_summarization.md) for reference
fields, raw-response requirements and profile selection.
