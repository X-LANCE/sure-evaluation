# MME test conversion

Converts the four MME test Parquet shards into the canonical vision sample
manifest and a pair-group manifest. Each `question_id` must occur exactly
twice; the pair metadata is needed for MME ACC+.
