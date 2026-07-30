# Report Template Profiles

This directory contains the selectable template-retrieval profiles that convert structured
diagnostic evidence into final thyroid ultrasound reports.

- `default`: report style used for SMU-HMC and ZJH-TS. It retrieves nodule descriptions and
  impression clauses from the default template banks, with whole-impression retrieval retained as
  a fallback.
- `KMVE`: report style used for KMVE, including its tokenizer, bank schema, placeholders, and
  report-assembly rules.

Each profile keeps its own code and template-bank schema. New reporting styles should be added as
independent profile directories and adapters, then validated with structured diagnostic evidence
generated from the corresponding public dataset.

The stable runtime interface is `thyrgagent.report_profiles.ReportProfileRegistry`.
