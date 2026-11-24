# Report Generation Experiments

These entrypoints reproduce the complete ThyroidXAgent report-generation workflow without starting
the web frontend, Online Adapter, MCP server, or standalone GPU service.

## Workflow

```text
Ultrasound images
  -> preprocessing and region recognition
  -> Planner and ReAct medical-tool execution
  -> structured diagnostic evidence
  -> report-template retrieval and completion
  -> final report
```

The structured diagnostic evidence JSON stores observable tool outputs, image metadata, the
execution plan, the selected report profile, and the reference report when available. The final
report is generated from this evidence through `ReportProfileRegistry`.

## Report profiles

- `default`: reporting style used for SMU-HMC and ZJH-TS.
- `KMVE`: reporting style used for KMVE.

Profile implementations and template banks are under `report_profiles/`.

## Recommended entrypoints

Configure `experiments/scripts/config.local.sh`, then choose one runtime.

Process-local Transformers GPT-OSS:

```bash
bash experiments/scripts/02_report_generation_transformers.sh
```

GPT-OSS served by vLLM:

```bash
bash experiments/scripts/01_report_generation_vllm.sh
```

Both modes use the same preprocessing, Planner, ReAct executor, medical tools, structured-evidence
schema, and report profiles. They differ only in how GPT-OSS is loaded and served.

## Static rule-controller baseline

`bash experiments/scripts/03_static_rule_controller.sh` runs the static baseline
(`static_controller.py`). It replaces only the LLM Planner and ReAct executor with fixed
tool-calling rules. Preprocessing, medical tools, model weights and report profiles are the same as
for ThyroidXAgent, because both build their tools from the same `THYRG_MODEL_ROOT` and tool
configuration; this includes the TI-RADS feature classifier in `model_weights/tirads_classifier`,
whose training data exclude the SMU-HMC test patients. The two workflows therefore differ only in
how the tools are called.

## Dataset-specific commands

SMU-HMC:

```bash
python -m experiments.report_generation.run_smu_hmc_transformers \
  --transformers-model-path /path/to/gpt-oss-20b \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/extracted/SMU-HMC \
  --report-template-profile default \
  --output-dir experiments/outputs/report_generation/transformers/smu_hmc \
  --resume
```

KMVE:

```bash
python -m experiments.report_generation.run_kmve_transformers \
  --transformers-model-path /path/to/gpt-oss-20b \
  --test-set /path/to/extracted/KMVE/new_Thyroid2.json \
  --data-root /path/to/extracted/KMVE \
  --split test \
  --report-template-profile KMVE \
  --output-dir experiments/outputs/report_generation/transformers/kmve \
  --resume
```

ZJH-TS:

```bash
python -m experiments.zeroshot.prepare_zjh_ts_manifest \
  --input /path/to/ThyroidOpenDB/MedXAgentDatasets/ZJH-TS/test_150cases_manifest.csv \
  --image-root /path/to/extracted/ZJH-TS \
  --output experiments/outputs/prepared_inputs/zjh_ts_manifest.csv

python -m experiments.report_generation.run_zjh_ts_transformers \
  --transformers-model-path /path/to/gpt-oss-20b \
  --manifest experiments/outputs/prepared_inputs/zjh_ts_manifest.csv \
  --report-template-profile default \
  --output-dir experiments/outputs/report_generation/transformers/zjh_ts \
  --resume
```

For vLLM, use the corresponding entrypoint without `_transformers` and set
`--llm-runtime openai_compatible` together with the LLM endpoint environment variables documented
in `config.example.sh`.

## Resume and report-only execution

`--resume` reuses completed structured-evidence files and continues missing cases.

To regenerate reports from an existing evidence directory without running medical tools again:

```bash
python -m experiments.report_generation.run_smu_hmc \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/extracted/SMU-HMC \
  --structured-evidence-dir /path/to/structured_diagnostic_evidence \
  --skip-evidence-generation \
  --report-template-profile default \
  --output-dir /path/to/new_report_output
```

## Output layout

```text
<output-dir>/
├── structured_diagnostic_evidence/<case_id>.json
├── structured_evidence_failures.json
├── generated_reports_thyrgagent_<dataset>.json
├── batch_results_<dataset>.json
├── run_summary.json
├── progress.log
├── runtime_artifacts/
├── runtime_logs/
└── runtime_state/
```

The dataset identifiers written by the public entrypoints are `smu_hmc`, `kmve`, and `zjh_ts`.
