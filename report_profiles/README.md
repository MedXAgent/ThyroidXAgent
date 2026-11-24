# Report Template Profiles

This directory contains the selectable template-retrieval profiles that convert structured
diagnostic evidence into final thyroid ultrasound reports.

- `default`: report style used for SMU-HMC and ZJH-TS. It retrieves nodule descriptions and
  impression clauses from the default template banks, with whole-impression retrieval retained as
  a fallback.
- `KMVE`: report style used for KMVE. Its template bank is built from the KMVE training reports
  after excluding 406 reports that are near-duplicates of test reports (`banks/excluded_training_uids.json`),
  with the same procedure as the default library: nodule sentences become slot templates filled from
  the tool evidence, and gland sentences are selected by the gland size, parenchymal echo and
  vascularity reported by the gland-captioning tool. Nodule sizes stay masked as in the KMVE reports.

Each profile keeps its own code and template-bank schema. New reporting styles should be added as
independent profile directories and adapters, then validated with structured diagnostic evidence
generated from the corresponding public dataset.

The stable runtime interface is `thyrgagent.report_profiles.ReportProfileRegistry`.

## Safety review (default profile)

For the `default` profile, `ReportProfileRegistry.generate` also attaches a safety review to the
generation debug output (`report_generation_debug["safety"]`); the report text is unchanged. The
safety review contains the draft written by the generator's safety policy (`policy="safety"`, which
writes only statements supported by the tool outputs), a colour for every sentence (red: mandatory
review; yellow: focused check; grey: to be completed by the physician; green: no safety rule
triggered), the review level of the case (full review, focused check or routine review), and links
from report keywords to the frames and tool outputs behind them.
The rules in `thyrgagent/safety_review.py` were frozen on 2026-10-29 for the physician safety study.

In the web demo, the **Safety review** switch of the Review Dashboard shows this draft. Keywords,
sentences and the full text can be edited, and selecting a keyword, a sentence or a frame opens its
evidence. Set `THYRG_SAFETY_REVIEW=0` to skip the computation. The `KMVE` profile has no safety
review.
