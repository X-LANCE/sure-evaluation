# ChartQA task route

The route evaluates the public `test` split with relaxed accuracy. Numeric
answers allow a five percent relative error; Yes/No answers use the shared
yes/no extractor; text answers extract the final answer segment before
normalized exact matching. Reports include numeric/text/yes-no scores,
human/augmented source breakdowns, and per-sample extraction details.

Pipeline ID: `chartqa.any.relaxed_accuracy.conversion_vision_chartqa_test_v2.chartqa_relaxed_v2`.

See the [public task guide](../../../../../docs/tasks/chartqa.md) for input roles,
exact routes, score units, environment requirements, and CLI examples.
