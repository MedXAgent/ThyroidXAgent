# Original SMU-HMC build scripts

These files are the scripts that built the SMU-HMC (default profile) template banks, copied unchanged except for
the edits listed below. `thyrgagent.template_builder.pipeline` calls their `main()` functions in order.

| file | original script | edits |
|---|---|---|
| `tokenize_reports.py` | `tokenize_train_reports.py` | example paths in the docstring replaced by `/path/to/` |
| `step1_filter.py` | `step1_filter_by_completeness_v2.py` | example paths in the docstring replaced by `/path/to/` (only `normalize_tokenized_report` is used) |
| `step2_sections.py` | `step2_split_sections_v2.py` | none |
| `step3_sentences.py` | `step3_split_sentences.py` | none |
| `step4_delex.py` | `step4_delex_v2.py` | none |
| `step5_stats.py` | `step5_template_stats_v4.py` | none |
| `step7_bank_v4.py` | `step7_build_template_bank_v4.py` (version with `--filter_gland`) | the two filter word lists moved from `main()` to module level (`NODULE_BAD_CUES`, `GLAND_NODULE_ECHO_CUES`; values unchanged); date and change markers removed from comments |
| `bank_v5.py` | `step1_create_template_bank_v5.py` | example path in the docstring replaced by `/path/to/`; the curation settings moved from `main()` to module level (values unchanged); `EXCLUDE_TEXTS` (exclusion by template text, empty by default) added |
| `nodule_bank_v6.py` | `stepB_build_nodule_template_bank_v6.py` | comments only: one remark removed, one change marker removed |
| `impression_bank.py` | `step2_build_impression_bank.py` | example path in the docstring replaced by `/path/to/` |
| `impression_clause_bank.py` | `step2_build_impression_clause_bank.py` | the jieba user-dictionary path (a path on the original server) replaced by the module variable `USERDICT_PATH`, set by the pipeline |

Line endings were normalised to LF. With `configs/smu_hmc.json` (manual curation written as template texts instead
of indices) the pipeline reproduces every intermediate file of the original build and the four banks of
`report_profiles/default/banks/` from the SMU-HMC training reports and their completeness scores.
