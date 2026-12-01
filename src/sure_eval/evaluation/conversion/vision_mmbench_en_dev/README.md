# MMBench English dev conversion

The Hugging Face Parquet already contains CircularEval-expanded rows. The
converter recovers `base_id` and `round_id` from the encoded `index`, validates
the option multiset and answer text across rounds, and writes a group manifest
for all-correct-per-question scoring.

MMBench contains a source-side exception where four option columns are
published with three rounds: A-C are circularly shifted while a meta option in
D (`all/none/both` variants) remains fixed. The converter validates that exact
pattern and records it as `source_three_round_meta_option`, with an effective
round count of three. Other incomplete groups remain incomplete and are not
filled with synthesized rows.
