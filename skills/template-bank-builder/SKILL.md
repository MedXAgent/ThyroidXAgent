---
name: thyroid-template-bank-builder
description: Build an experimental report-template profile for ThyroidXAgent from a user's corpus of Simplified Chinese thyroid ultrasound reports with the procedure that built the SMU-HMC template library, check the reports the profile generates, and iterate with the user, so the agent can write reports in that corpus' style.
---

# Thyroid Template-Bank Builder (experimental)

Use this skill when a user wants ThyroidXAgent to write reports in the style of their own report corpus
("import a report corpus", "build a template bank / profile for our hospital").

The builder extracts templates from the user's real report sentences with fixed rules; it never writes or edits
template text. The result is a profile in the format of the default (SMU-HMC) profile, and the default report
generator uses it unchanged. Built profiles are marked experimental and have no safety review.

## Commands

`python -m thyrgagent.template_builder <command>`; every command prints JSON.

| command | what it does | data sent to the LLM endpoint |
|---|---|---|
| `selftest` | robustness suite: builds synthetic corpora written in different styles and checks the results | none |
| `inspect --corpus F --dry-run` | corpus summary, plus a build that installs nothing and reports what the rules recognise | none |
| `suggest --corpus F --out vocabulary.json` | proposes the corpus vocabulary (wording next to 边界 / 形态 assigned to the generator's values) | candidate phrases, up to two nodule fragments each |
| `build --corpus F --name N` | builds and installs the profile, then runs `validate` and saves `build/validation.json` | every training report (completeness), unless scores are precomputed; candidate phrases when the vocabulary is `auto` |
| `validate --profile N` | generates reports for synthetic tool results and lists problems with the template of each | none |

`inspect`, `suggest` and `build` take `--config` (a JSON file or a name in `thyrgagent/template_builder/configs/`)
and `--overrides '<JSON object>'`; `inspect` and `build` take `--vocabulary vocabulary.json`.

## What the builder does

It runs the original SMU-HMC build steps (`thyrgagent/template_builder/legacy/`): tokenise with jieba and the
technical-word dictionary; keep training reports whose ThyClinScore report completeness is >= 0.9 (an LLM structures
each report; sections the corpus never contains get weight 0); split sections and sentences; replace sizes and TI-RADS
categories by slots; classify sentences (measurement, gland, nodule, lymph node, impression); merge identical
templates, apply frequency thresholds and build the four banks with their BM25 indexes.

For corpora other than SMU-HMC it adds (all off in `configs/smu_hmc.json`, which reproduces the default banks exactly):
- normalisation of headings (超声所见, 检查所见, 诊断意见 ...), size and TI-RADS forms, and masking tokens (`_2DS_`);
- exclusion of training reports that are near-duplicates of test reports (character 3-gram Jaccard >= 0.9);
- automatic curation instead of the manual review of the SMU-HMC build: gland, measurement and lymph-node templates
  with masks or numbers, review cues (postoperative, bedside ...), nodule descriptions, or a statement on whether there
  is a lesion (未见明确占位性病变; the generator chooses the gland sentence without the nodules) are excluded; of the
  lymph-node sentences only the corpus' most frequent negative one is kept (the generator writes one only when no
  abnormal node is found);
- slots for nodule facts the generator fills from tool outputs: location, margin, shape, vascularity and echogenicity
  (also after a quantity word: 可见一低回声结节); nodule templates that still write such a fact as text (including a
  lobe besides the location slot, 左叶大者…, and a mixed composition, 囊实混合回声) are excluded, because the same fact
  would be written for every case;
- a count-aware choice of nodule templates: a lobe with several nodules gets a template that states several nodules
  or lists the size of each, when the bank has one (the default generator matches counts only for SMU-HMC wording);
  the build warns when the bank has none;
- a corpus vocabulary for wording next to 边界 / 形态 that the slot lists do not contain (边界光整, 形态呈椭圆形): an
  LLM labels phrases found in the corpus with a closed set of values (边界 清 / 欠清, 形态 规则 / 欠规则);
- a lexicon, so that slots are filled with the corpus' own wording (边界光整 rather than 边界清);
- checks: Simplified Chinese only; the build stops with the reason when the rules recognise too little of the corpus
  or no gland or nodule template remains.

## Input

A `.jsonl`, `.json` (list) or `.csv` file, one de-identified Simplified Chinese report per record
(`schemas/corpus-record.schema.json`):

| field | required | notes |
|---|---|---|
| `report_id` | yes | unique |
| `findings` | yes, unless `report` | 超声所见 text |
| `impression` | no | 超声提示 text |
| `report` | no | full text with headings (instead of findings + impression) |
| `patient_id` | no | |
| `split` | no | `train` (default), `val` or `test`; only `train` builds; `test` is used for the near-duplicate check |

Several hundred complete training reports are needed. The completeness LLM is set by
`THYRG_TEMPLATE_BUILDER_LLM_BASE_URL`, `THYRG_TEMPLATE_BUILDER_LLM_MODEL` and `THYRG_TEMPLATE_BUILDER_LLM_API_KEY_ENV`
(default: Poe GPT-4o-mini, key in `POE_API_KEY`). When reports may not leave the site, use a local endpoint
(`docs/demo/README.md`, "Importing a Report Corpus") or precomputed scores (`completeness.method = "precomputed"`).
LLM structuring is not exactly repeatable; for a reproducible profile keep `completeness_scores.json` of one build
(`--keep-work`) and rebuild with the precomputed scores.

## Procedure

Show the user the result of every step. The user decides every config change, vocabulary assignment and exclusion;
keep a note of each decision and its reason.

### 0. Check the installation (once)

`python -m thyrgagent.template_builder selftest` must end with `"passed": true`. Otherwise stop and report the failing
case.

### 1. Inspect the corpus

```bash
python -m thyrgagent.template_builder inspect --corpus reports.jsonl --dry-run [--sample 1000]
```

The dry run makes no LLM call (every report counts as complete) and installs nothing. Read `dry_run` and act on what
it shows:

| the dry run shows | what to do |
|---|---|
| `error`: Traditional Chinese, or not Chinese | Stop: only Simplified Chinese reports are supported; the user converts the corpus first. |
| `coverage.findings_report_share` < 0.8, or the corpus' headings in `heading_candidates` | Add the headings to `normalization.heading_aliases` (`{"findings": [...], "impression": [...]}`). |
| gate "impression heading not recognised" | Add the heading to `normalization.heading_aliases.impression`. |
| high `coverage.unrecognised_share` (see `unrecognised_examples`) | For a systematic surface difference, propose `normalization.text_replacements` (`[old, new]` pairs applied before tokenisation). Otherwise tell the user which part of the corpus the rules do not cover. |
| `mask_tokens` in the summary | Masked values are mapped from their context (`dry_run.normalization.size_aliases`); confirm, or set `normalization.size_aliases`, e.g. `["_2DS_", ["_3DS_", "1.0×1.0×1.0mm"]]`. |
| `unknown_wording.lobe_first_sentences` | Nodule sentences start with the lobe (右叶见...); the location slot is only made after 甲状腺. Check the examples and propose `text_replacements` such as `[["。左叶", "。甲状腺左叶"], ["。右叶", "。甲状腺右叶"]]`. |
| `unknown_wording.margin` / `.shape` | Go to step 2. |
| `nodule_excluded` (with `nodule_excluded_examples`) | Explain the reasons. A reason caused by a surface form is fixed with `text_replacements`: e.g. vascularity written as text in `CDFI示：...` → `[["CDFI示：", "CDFI："]]` (done automatically when CDFI示 is the more frequent form, see `dry_run.normalization`). Do not change thresholds unless the user asks. |
| `would_install: false` | Explain `gate_failures` and fix them with the rows above, or stop. |

Repeat the dry run with `--overrides '<JSON>'` after each change until `would_install` is true and the user agrees.

### 2. Corpus vocabulary (when `unknown_wording` lists margin or shape wording)

```bash
python -m thyrgagent.template_builder suggest --corpus reports.jsonl [--overrides '<JSON>'] --out vocabulary.json
```

Show a table of each phrase with its count, the proposed value (`vocabulary`) and its example fragments
(`unknown_wording.examples`), and the `rejected` list. Phrases from gland or lymph-node descriptions are filtered out
before the LLM sees them, but check the examples: remove an assignment, or set it to `"none"`, when the phrase does not
describe the nodule's margin or shape. Values are only 边界 `清` / `欠清` and 形态 `规则` / `欠规则`; phrases that are not
candidates are dropped by the build. After the user has edited `vocabulary.json`, check the effect:

```bash
python -m thyrgagent.template_builder inspect --corpus reports.jsonl --dry-run --vocabulary vocabulary.json
```

### 3. Build

```bash
python -m thyrgagent.template_builder build --corpus reports.jsonl --name hospital_a --label "Hospital A" \
    --vocabulary vocabulary.json --overrides '<JSON from step 1>'
```

The profile is installed in `THYRG_USER_REPORT_PROFILE_DIR` (default `<THYRG_DATA_DIR>/report_profiles`); add
`--overwrite` to rebuild it. Intermediate files contain report text and are deleted unless `--keep-work`.

### 4. Validate and review

The build result shows `validation` (verdict and problem counts); the details are in `build/validation.json` (rerun
with `validate --profile hospital_a`). The cases are synthetic tool results: nodules in the left lobe, the right lobe,
both lobes or two in one lobe (left or right), both margin classes, with and without Doppler images, cystic / solid /
mixed nodules, echogenic foci, TI-RADS 3-5, homogeneous and heterogeneous gland descriptions, a lymph-node case and a
case without nodules. Show the user `wording`, a few `reports`, and every check with its examples (`case`, `text`,
`template`):

| check | meaning and what to do |
|---|---|
| `margin_differs`, `shape_differs`, `vascularity_differs`, `echogenicity_differs`, `composition_differs`, `lobe_without_nodule`, `doubled_character` | A nodule template writes a fact as text, or a vocabulary assignment is wrong: correct the vocabulary, or exclude the template. If the wording is a lobe, count or composition variant the rules do not know, report it to the user (the word lists are at the top of `quality.py`). |
| `nodule_count_differs` | A lobe with several nodules is written with a single-nodule template (可见一…). Usually the bank has no clean template for several nodules (see the build warning): note it; more training reports may help. |
| `position_stated` | A nodule template states where in the lobe the nodule lies (大者位于中部, 上极); the tools do not report it, so it is the same for every case. A review item: keep it if the user accepts the detail, or exclude the template (a template for several nodules then may not be replaced, and the count falls back to one). |
| `slot_left`, `mask_left` | A template keeps a slot or masking token the generator cannot fill: exclude the template. |
| `lesion_denied`, `parenchyma_differs` | The gland sentence, which the generator chooses from the gland description alone, contradicts the tool result: exclude that gland template if the corpus has better ones (check with `validate` after the rebuild); otherwise note it. |
| `tirads_differs` | An impression clause keeps a fixed TI-RADS category; impression clauses cannot be excluded by text, so note it. |
| `lymph_node_differs` | The lymph-node template states the opposite of the tool result: exclude it. |
| `nodule_sentence_missing`, `empty_findings`, `empty_impression` | Too few templates for this kind of case: more training reports are needed; report it. |
| `traditional_characters`, `latin_words` | The corpus contains such text: fix the corpus. |

To exclude templates, rebuild with `--overwrite` and the template texts in the overrides: nodule templates in
`nodule_bank.exclude_texts`, gland, measurement and lymph-node templates in `bank_v5.exclude_texts`
(`{"seen_gland": [...], "seen_measure": [...], "seen_ln": [...]}`). Then validate again. Also show
`build/build_report.json` (counts per step, warnings), `build/auto_excluded_templates.json`,
`build/review_candidates.json` and `lexicon.json`.

### 5. Use

The profile appears on the Review Dashboard's Template Banks page (marked Experimental) and is selected when a case is
started. The page's "Import report corpus" runs step 3 with the default settings (masking tokens guessed from their
context, vocabulary proposed by the LLM during the build) and saves the same `build/` files, including
`validation.json`. Reports are generated where the tools run: with `THYRG_TOOL_BACKEND=http`, start the GPU tool
service with the same `THYRG_USER_REPORT_PROFILE_DIR` (or `THYRG_DATA_DIR`) as the online adapter. The `mock` and
`replay` backends return saved reports and do not use profiles.

## Boundaries

- Do not author, paraphrase or hand-edit templates or bank files; change the corpus or the config and rebuild.
- Config changes, vocabulary assignments and exclusions are the user's decisions; record each with its reason.
- Do not print or store API keys; do not send reports anywhere except the configured completeness endpoint.
- `validate` uses synthetic tool results; a passing verdict does not replace reviewing reports of real cases.
- Built profiles are experimental: they are not part of the published evaluation, and the safety review of the
  default profile is not attached to them.
