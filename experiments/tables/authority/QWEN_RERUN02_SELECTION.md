# Final Selection Update: ZJH-TS Qwen rerun02

Date: 2026-07-14

The final ZJH-TS Qwen3.5 Plus row now uses the second complete zero-shot rerun.
All SMU-HMC, KMVE, ThyroidXAgent, static-pipeline, and ablation values remain unchanged.

## Selected source

- Generated reports: `qwen_zeroshot_zjh_ts_rerun_02_20260714/generated_reports_qwen3.5-397b-a17b.json`
- NLG evaluation: `qwen_zeroshot_zjh_ts_rerun_02_20260714/evaluation/nlg/`
- Medical-semantic evaluation: `qwen_zeroshot_zjh_ts_rerun_02_20260714/evaluation/medical_semantic/zjh_ts_150/`
- Cohort: fixed ZJH-TS subset of 150 report IDs
- Bootstrap: seed 42, 10,000 samples

## Final Center353-159 Qwen row

| n | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | FDR | Feat Acc | F1 Score | Complete | Consist | ThyClin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 159 | 0.4977+/-0.0186 | 0.3978+/-0.0166 | 0.3209+/-0.0148 | 0.2594+/-0.0133 | 0.3508+/-0.0076 | 0.5331+/-0.0126 | 0.5679+/-0.0535 | 0.5550+/-0.0436 | 0.4047+/-0.0472 | 0.9586+/-0.0081 | 0.4826+/-0.0212 | 0.4592+/-0.0219 |

## Final ZJH-TS-150 Qwen row

| n | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | FDR | Feat Acc | F1 Score | Complete | Consist | ThyClin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | 0.4964+/-0.0182 | 0.3965+/-0.0162 | 0.3196+/-0.0145 | 0.2581+/-0.0131 | 0.3508+/-0.0076 | 0.5314+/-0.0125 | 0.5781+/-0.0558 | 0.5464+/-0.0465 | 0.3902+/-0.0485 | 0.9575+/-0.0086 | 0.4767+/-0.0219 | 0.4520+/-0.0220 |

## Updated deliverables

- `overleaf_tables_tirads_clean_final_20260714.tex`
- `final_table_tirads_clean_final_20260714.tsv`
- `final_table_tirads_clean_final_20260714.csv`
- `Nature绘图/子图/原版_2026_7_14/`

The static-rule-controller radar plots were not regenerated because they compare only
Static Rule Controller with ThyroidXAgent and do not contain Qwen values.
