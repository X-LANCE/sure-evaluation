# MathVista testmini conversion

Converts the 1,000-row MathVista `testmini` Parquet split into the canonical
vision sample manifest. Multiple-choice rows keep the source answer text and
record all matching option indices, because one source item has duplicate
choices (`18`, `18`). Integer and float answers use the `numeric` task type;
list answers use `free_form`. The original MathVista `query` is retained as
the prompt so its answer-format instructions are available to model adapters.
