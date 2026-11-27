# Frozen Zero-shot Prompt

`final_zh_prompt_source.py` and `kmve_prompt_source.py` are retained as source-literal archives so
the release can extract the exact dataset-specific `SYSTEM_PROMPT` values used in the paper with
`ast.literal_eval`. They are not primary experiment entrypoints and should not be executed
directly. Use `python -m experiments.cli zeroshot-poe`.
