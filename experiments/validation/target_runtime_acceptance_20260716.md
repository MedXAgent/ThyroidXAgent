# Target-server Runtime Acceptance, 2026-07-16

This record summarizes the sanitized results returned from the GPT-OSS test server. Raw logs remain
outside the public release because they contain server paths and environment details.

## Passed

| Component | Scope | Result |
|---|---:|---|
| Experiment regression subset | 21 tests | passed |
| Final zero-shot matrix | 8/7/8 | passed |
| Center353 manifest rebase | 159 rows | passed |
| Process-local Transformers GPT-OSS | SMU-HMC 10 cases | 10/10, no Phase 1 failures |
| KMVE checkpoint inference | SMU-HMC 2 cases | 2/2 after correcting tokenizer annotation |
| KMVE checkpoint inference | ZJH-TS 2 cases | 2/2 after correcting tokenizer annotation |
| MedGemma | SMU-HMC/KMVE/ZJH-TS, 2 each | 6/6 |
| LLaVA-Med | SMU-HMC/KMVE/ZJH-TS, 2 each | 6/6 |

The Transformers GPT-OSS run loaded the shared 20B model once, completed preprocessing,
Planner/ReAct execution, all required medical tools, and `default` report generation for all
10 cases.

## KMVE Annotation Correction

The initial KMVE attempt incorrectly passed the approximately 1 MB KMVE test-set
`new_Thyroid2.json` as the checkpoint tokenizer annotation. That produced a 660-versus-2288
vocabulary mismatch in `tgt_embed` and `logit` parameters.

The checkpoint requires the approximately 17 MB `new_thyroid_kmve.json`. With that file, both
external-center smoke tests completed successfully. Release documentation and runtime error
messages were corrected accordingly.

## Remaining External Checks

- A real Poe request has not yet been sent through the release runner.
- The returned LLaVA-Med smoke outputs for all three datasets are English; Poe translation has not
  yet been executed.
- The returned log did not include `compare_phase1` against historical contexts.
- The returned server ran the focused 21-test experiment suite rather than the current complete 223-test
  repository suite.

The last two items are strict release-audit supplements; the returned logs already establish that
the new Transformers and local-model runtime paths execute successfully.
