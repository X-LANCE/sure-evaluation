# ADD task implementation

The [public ADD guide](../../../../../docs/tasks/add.md) defines the JSONL input
contracts, metric definitions, exact routes, and reproducible CLI examples.

The task aligns clip labels and scores by key before invoking
[`scoring/det_eer`](../../nodes/scoring/det_eer/README.md) for the default EER,
[`scoring/det_rate`](../../nodes/scoring/det_rate/README.md) for FAR and FRR
at constrained operating points, `scoring/add_min_dcf` for configurable minDCF,
or `scoring/tdcf_asvspoof2019` for ASVspoof 2019 LA min t-DCF.
