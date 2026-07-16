# Experiment Data and Release Boundary

## Public release layer

The following are intended to travel with the code release after institutional review:

- experiment source code and dependency lists;
- dataset aliases, expected counts, and fixed ZJH-TS report IDs;
- final aggregate CSV/TSV/Overleaf tables;
- template-profile code and frozen banks already stored at project root;
- small synthetic or explicitly approved regression fixtures.

## Controlled private layer

Do not publish `private_repro/` without data-governance, de-identification, and license approval. It
contains Phase 1 clinical contexts, report text, model outputs, structuring caches, and per-case
evaluation results. Raw images remain outside both layers.

The public code references the controlled bundle through `THYRG_EXPERIMENT_DATA_ROOT`; no clinical
artifact is copied into `experiments/`.

## Known reproducibility boundary

- Phase 1 to report generation is deterministic under the frozen report profiles.
- NLG metric bootstrap is deterministic with seed 42 and 10,000 resamples.
- Fresh medical-semantic structuring uses an LLM and is stochastic.
- The paper table therefore uses selected archived per-case ThyClin rows.
- The assembled source bundle does not contain raw generation JSON for every ZJH-TS baseline or
  per-case Center353-159 ThyClin rows for every model. The frozen aggregate table is the authority
  for those unavailable historical artifacts.

## Credentials

Never store API keys in source, JSON outputs, notebooks, shell history examples, or configuration
files committed to Git. Use environment variables such as `POE_API_KEY`.
