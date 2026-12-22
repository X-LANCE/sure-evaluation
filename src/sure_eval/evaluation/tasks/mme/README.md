# MME task route

The MME task exposes two metrics through the same scoring node:

- `acc`: single-question ACC;
- `acc_plus`: paired ACC+, where both questions sharing one `pair_id`
  must be correct.

The executor consumes the converted MME `samples.jsonl` and a model
`predictions.jsonl` file. The report contains both ACC and ACC+ as well as
category and per-pair diagnostics.

See the [public task guide](../../../../../docs/tasks/mme.md) for input roles,
exact routes, score units, environment requirements, and CLI examples.
