# Short-answer QA

The default metric remains the SURE local `exact_match` protocol. Additional
LongBench `f1` profiles cover MultiFieldQA-en and TriviaQA under separate exact
pipeline IDs. Input roles are `ref` and `hyp`, keyed by `instance_id`; reference
and raw-response contracts differ by protocol. See the
[task guide](../../../../../docs/tasks/text_qa.md) for selection and examples.
