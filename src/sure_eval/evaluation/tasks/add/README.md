# ADD task implementation

The [public ADD guide](../../../../../docs/tasks/add.md) defines the JSONL input
contract, EER semantics, exact route, and reproducible CLI example.

The task aligns clip labels and scores by key before invoking
[`scoring/det_eer`](../../nodes/scoring/det_eer/README.md).
