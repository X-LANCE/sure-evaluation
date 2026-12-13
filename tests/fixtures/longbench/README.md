# Frozen LongBench test oracle

`official_reference.json` contains the exact UTF-8 source text and SHA256 of
`LongBench/metrics.py` and `LongBench/eval.py` from THUDM/LongBench revision
`2e00731f8d0bff23dc4325161044d0ed8af94c1e`. The source is JSON-encoded to preserve
its bytes without introducing upstream whitespace into repository source files.

The protocol tests compile only the selected official metric definitions and
the official `scorer` function using Python AST. Dataset inference, command-line
execution and heavyweight unrelated imports are not executed. This independently
checks the adapter's preprocessing, score aggregation and per-dataset metric
selection. No download or model request happens during tests. ROUGE cases use
the optional pinned `rouge==1.0.1` package.

Original project: https://github.com/THUDM/LongBench
License: MIT; the upstream notice is retained in `LICENSE.LongBench`.
