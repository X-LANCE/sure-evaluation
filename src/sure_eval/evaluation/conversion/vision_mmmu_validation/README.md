# MMMU validation conversion

Converts all 30 MMMU subject validation shards. Multiple images stay ordered
by their `image_n` slot and the original `<image n>` placeholders remain in the
question text. The source `options` string is parsed with
`ast.literal_eval`, never with `eval`.
