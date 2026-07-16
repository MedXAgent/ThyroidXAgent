# Final Experiment Run Status

Recorded: 2026-07-16.

## Finalized components

| Component | Dataset/count | Final policy | Status |
|---|---|---|---|
| ThyroidXAgent report generation | SMU-HMC 400 | `default` | complete |
| ThyroidXAgent report generation | KMVE 492 | `KMVE` | complete |
| ThyroidXAgent report generation | ZJH-TS-159 | `default` | complete |
| Fixed paper subset | ZJH-TS 150 | fixed report-ID list | complete |
| Qwen zero-shot | ZJH-TS-159/150 | rerun02, five images, seed 42 | complete |
| Final zero-shot matrix | SMU-HMC/KMVE/ZJH-TS | 8/7/8 models | release entries complete |
| NLG CI | final rows | seed 42, 10,000 bootstrap samples | complete |
| Medical semantic CI | final rows | frozen ThyClin evaluator | complete |
| Tool ablation | 400/492/159/150 | four cumulative configurations | complete |
| Static Rule Controller | final datasets | v6 report bank where applicable | complete |

## Selected semantic runs

- SMU-HMC ThyroidXAgent clean: run04.
- KMVE ThyroidXAgent clean: run01.
- ZJH-TS ThyroidXAgent clean: selected run02 source.
- ZJH-TS Qwen: semantic evaluation of zero-shot rerun02.

Fresh LLM structuring is an independent replication. It is not expected to match every archived
per-case structure or aggregate number.

## Final authority

- `tables/authority/final_results.csv`: machine-readable 39-row authority.
- `tables/authority/final_results.tsv`: spreadsheet companion.
- `tables/authority/overleaf_tables.tex`: paper-facing four tables.
- `tables/authority/QWEN_RERUN02_SELECTION.md`: Qwen rerun selection record.
- `manifests/reproduction_artifacts.json`: expected public/private artifact registry.

## Current implementation status

- Existing image-to-Phase-1 experiments support vLLM/OpenAI-compatible and process-local
  Transformers GPT-OSS modes.
- Frozen Phase 1 contexts can be converted to reports without loading medical models or an LLM.
- The finalized zero-shot layer covers five Poe models plus LLaVA-Med and MedGemma on all three
  datasets, and KMVE on the two external centers. KMVE itself is excluded from the KMVE test set.
- Poe generation uses frozen dataset prompts, random five images with seed 42 for SMU-HMC/ZJH-TS,
  and the first 15 images for KMVE. Local Qwen3.5-27B is intentionally absent from the final matrix.
- NLG, ThyClin bootstrap, ablation generation/evaluation, and table validation have portable CLI
  entrypoints.
- Production MCP/LangGraph/report workflow code was not changed by this experiment organization.

## 2026-07-16 end-to-end NLG validation

After installing `pycocoevalcap==1.2`, `pycocotools==2.0.11`, and confirming Java 8, the archived
Qwen rerun02 report JSON was rescored from text:

- 159/159 report IDs aligned;
- BLEU-1..4, METEOR, and ROUGE-L matched the historical per-case CSV at eight decimal places;
- all six Center353-159 bootstrap rows matched exactly;
- filtering the newly computed scores by the fixed 150 IDs reproduced the final ZJH-TS Qwen row;
- the historical Qwen policy is `center_policy=per_case`, `seed=42`, `job_index=3`, 10,000 samples.

The validation identified and fixed two release-evaluator issues: bootstrap indices are now sampled
once per cohort and reused across metrics, and corpus/per-case centers plus RNG job position are
explicit CLI parameters.

## 2026-07-16 zero-shot release audit

- Final matrix validated as SMU-HMC 8, KMVE 7, and ZJH-TS 8 models.
- Frozen Poe prompt hashes and dataset image-selection policies match the refreshed archive.
- Dataset-specific Poe compatibility entries, LLaVA-Med, MedGemma, external-center KMVE, and
  dataset packing/rebasing helpers are present.
- Public verification and final table verification pass.
- Full repository regression: `223 passed`.
- Report-generation reproduction is exposed as two end-to-end scripts: vLLM and the recommended
  process-local Transformers path. Both retain Phase 1 contexts and final reports.
- Fresh ThyClin structuring defaults to Poe GPT-4o-mini and also supports one process-local
  Transformers instruction model.
- Public report profile names are `default` and `KMVE` across runtime, API, frontend, and experiments.

## 2026-07-16 target-server runtime acceptance

- Process-local Transformers GPT-OSS completed SMU-HMC 10/10.
- KMVE completed SMU-HMC 2/2 and ZJH-TS 2/2 after using the checkpoint-matched
  `new_thyroid_kmve.json` tokenizer annotation.
- MedGemma completed 2 cases on each of SMU-HMC, KMVE, and ZJH-TS.
- LLaVA-Med completed 2 cases on each of SMU-HMC, KMVE, and ZJH-TS.
- Remaining external checks are real Poe generation and translation of the English LLaVA-Med
  outputs before Chinese-reference evaluation.

See `validation/target_runtime_acceptance_20260716.md`.
