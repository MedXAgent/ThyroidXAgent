# Report Template Profiles

This directory contains frozen, selectable phase-to-report generators.

- `default`: default In-house/Center353 profile. It uses `nodule_template_bank_v6.json` and retains `impression_template_bank.json` as the legacy fallback after clause-level impression retrieval.
- `KMVE`: finalized KMVE profile with its center-specific tokenizer, bank schema, placeholders, and report assembly logic.

Do not merge the internal bank schemas or edit the frozen generator files in place. Add new datasets as new profile directories and adapters, then validate them against fixed phase contexts and exact expected reports.

The stable runtime interface is implemented by `thyrgagent.report_profiles.ReportProfileRegistry`.
