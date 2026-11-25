---
name: thyroid-template-bank-builder
description: Build an experimental report-template profile for ThyroidXAgent from a user's own corpus of Chinese thyroid ultrasound reports, using the procedure that built the SMU-HMC template library, so the agent can write reports in that corpus' style.
---

# Thyroid Template-Bank Builder (experimental)

Use this skill when a user wants ThyroidXAgent to write reports in the style of their own report corpus
("import a report corpus", "build a template bank / profile for our hospital").

The builder extracts templates from the user's real report sentences with fixed rules. It does not write
templates. The output is a profile in the format of the default (SMU-HMC) profile; the default report generator
uses it unchanged. Built profiles are marked experimental and have no safety review.

## What the builder does

`thyrgagent/template_builder` runs the original SMU-HMC build steps (`legacy/`):

1. tokenise each report with jieba and the technical-word dictionary;
2. keep training reports whose ThyClinScore report completeness is >= 0.9 (structured by an LLM with the
   ThyClinScore prompt; sections the corpus never contains get weight 0);
3. split findings/impression, split sentences, replace sizes and TI-RADS categories by slots;
4. classify sentences (measurement, gland, nodule, lymph node, impression), merge identical templates,
   apply frequency thresholds, and build the four banks with their BM25 indexes.

Additions for corpora other than SMU-HMC (all off in `configs/smu_hmc.json`):
- section headings (超声所见, 检查所见, 诊断意见 ...) and the surface forms of sizes and TI-RADS are normalised to the
  SMU-HMC forms before delexicalisation; masking tokens (e.g. `_2DS_`) are mapped from their context;
- training reports that are near-duplicates of test reports are excluded (character 3-gram Jaccard >= 0.9);
- automatic curation replaces the manual review of the SMU-HMC build (masks or numbers left, postoperative or
  bedside wording, nodule descriptions in measurement or gland sentences, templates seen once); nodule templates and
  impression sentences with slots the generator cannot fill from tool outputs are dropped;
- a lexicon maps the slot wording of the default generator to the corpus' own wording (e.g. 边界清 -> 边界清晰);
- a corpus vocabulary assigns wording next to 边界 / 形态 in nodule descriptions that the original slot lists do not
  contain (e.g. 边界光整, 形态呈椭圆形) to the values the generator writes (边界 清 / 欠清, 形态 规则 / 欠规则): the LLM
  labels phrases found in the corpus with this closed set (`suggest`), the build makes them slots, and the lexicon then
  writes the corpus' own phrase (边界光整) for the value. Phrases the LLM did not take from the candidates, and values
  outside the closed set, are dropped;
- checks: reports must be in Simplified Chinese (Traditional Chinese and other languages are rejected); nodule
  templates that write a fact as text instead of a slot (a lobe without the location slot, margin, shape or vascularity
  wording, a neck/lymph-node description) are dropped, because the same fact would be written for every case; a build
  stops with the reason when the rules recognise too little of the corpus (findings found, sentence types, an
  impression heading that is not recognised) or when no gland or nodule template remains.

`configs/smu_hmc.json` reproduces the default profile banks exactly from the SMU-HMC training reports.

## Input

A `.jsonl`, `.json` (list) or `.csv` file, one Simplified Chinese report per record (`schemas/corpus-record.schema.json`):

| field | required | notes |
|---|---|---|
| `report_id` | yes | unique |
| `findings` | yes, unless `report` | 超声所见 text |
| `impression` | no | 超声提示 text |
| `report` | no | full text with the headings 超声发现/超声所见 and 超声提示 (instead of findings + impression) |
| `patient_id` | no | |
| `split` | no | `train` (default), `val` or `test`; only `train` is used to build; `test` is used for the near-duplicate check |

Reports must be de-identified. During the completeness step every training report is sent to the configured LLM
endpoint (default: Poe GPT-4o-mini, key in `POE_API_KEY`). Set `THYRG_TEMPLATE_BUILDER_LLM_BASE_URL`,
`THYRG_TEMPLATE_BUILDER_LLM_MODEL` and `THYRG_TEMPLATE_BUILDER_LLM_API_KEY_ENV` to use a local endpoint when reports
may not leave the site (see `docs/demo/README.md`, "Importing a Report Corpus"), or supply precomputed scores
(`completeness.method = "precomputed"`). The vocabulary step sends the candidate phrases with up to two nodule
sentence fragments each to the same endpoint (`vocabulary.mode = "auto"`), unless a reviewed vocabulary is given.

LLM structuring at temperature 0 is not exactly repeatable across calls, so two builds of the same corpus can select
a slightly different set of reports. For a reproducible profile, keep the scores of one build
(`completeness_scores.json` in the work directory with `--keep-work`) and rebuild with `completeness.method =
"precomputed"`. A corpus that yields no gland or nodule templates is rejected (several hundred complete training
reports are needed).

## Procedure

1. **Inspect** the corpus with a dry run (no LLM call, nothing installed) and show the summary to the user:
   ```bash
   python -m thyrgagent.template_builder inspect --corpus reports.jsonl --dry-run [--sample 1000]
   ```
   Check splits, whether reports have impressions, size and TI-RADS forms, masking tokens and CDFI markers, and in
   `dry_run`: `would_install` and `gate_failures`, `coverage` (findings found, sentence types, numbers left),
   `heading_candidates` (headings not mapped), `nodule_excluded` with examples, and `unknown_wording` (wording next to
   边界 / 形态 in nodule descriptions that the slot lists do not contain).
2. **Draft config overrides** only for what the summary shows, and ask the user to confirm them. Typical items:
   masking tokens (`normalization.size_aliases`, e.g. `["_2DS_", ["_3DS_", "1.0×1.0×1.0mm"]]`), extra text
   replacements, the splits to use, section headings of this corpus (`normalization.heading_aliases`). Do not change
   thresholds unless the user asks. Never write template text.
   If `unknown_wording` lists phrases, propose the corpus vocabulary and show it to the user:
   ```bash
   python -m thyrgagent.template_builder suggest --corpus reports.jsonl --out vocabulary.json
   python -m thyrgagent.template_builder inspect --corpus reports.jsonl --dry-run --vocabulary vocabulary.json
   ```
   The user may remove or change assignments in `vocabulary.json` (values: 边界 清 / 欠清, 形态 规则 / 欠规则); the
   second command shows the effect (`unknown_wording` left, `would_install`).
3. **Build** (runs in its own process; writes `status.json` when `--job-dir` is given):
   ```bash
   python -m thyrgagent.template_builder build --corpus reports.jsonl --name hospital_a \
       --label "Hospital A" --vocabulary vocabulary.json --overrides '{"normalization": {"size_aliases": ["_2DS_"]}}'
   ```
   The profile is installed in `THYRG_USER_REPORT_PROFILE_DIR` (default `<THYRG_DATA_DIR>/report_profiles`).
   Intermediate files contain report text and are deleted unless `--keep-work`.
4. **Review with the user** (the user decides; you only point out):
   `build/build_report.json` (counts per step, warnings), `build/auto_excluded_templates.json`,
   `build/review_candidates.json`, and `lexicon.json`. To exclude or keep templates, rebuild with
   `bank_v5.exclude_texts` or `auto_curation` changed, and record why.
5. **Use**: the profile appears on the Review Dashboard's Template Banks page (marked Experimental) and is
   selected when a case is started. The web page's "Import report corpus" runs step 3 with default settings
   (masking tokens are then guessed from their context, and the vocabulary is proposed by the LLM during the build;
   both are listed in `build/build_report.json`, the vocabulary also in `build/vocabulary.json`).
   Reports are generated where the tools run: with `THYRG_TOOL_BACKEND=http`, start the GPU tool service with the
   same `THYRG_USER_REPORT_PROFILE_DIR` (or `THYRG_DATA_DIR`) as the online adapter. The `mock` and `replay`
   backends return saved reports and do not use profiles.

## Boundaries

- Do not author, paraphrase or hand-edit templates or bank files; change the corpus or the config and rebuild.
- Exclusions and lexicon changes are decided by the user; keep a note of each decision.
- Do not print or store API keys; do not send reports anywhere except the configured completeness endpoint.
- Built profiles are experimental: they are not part of the published evaluation, and the safety review of the
  default profile is not attached to them.
