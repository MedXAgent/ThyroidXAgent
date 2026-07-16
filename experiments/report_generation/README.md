# Report Generation Experiments

This directory contains the release-ready batch experiments corresponding to the historical TAge scripts:

| Historical script | Release entrypoint | Dataset |
| --- | --- | --- |
| `run_batch_test_new.py` | `run_inhouse.py` | InHouse test cohort |
| `run_batch_test_usdata.py` | `run_usdata.py` | USData / KMVE |
| `run_batch_center353.py` | `run_center353.py` | Center353 |
| `run_static_rule_controller_baseline.py` | `run_static_rule_controller_baseline.py` | Static controller ablation |

The historical result directories were:

```text
test_results_debug7_tirads_clean_tage/
test_results_usdata_tirads_clean_tage/
center353_batch_outputs_tirads_clean_tage/
```

They are reference outputs only and are not copied into the release because their cached contexts contain patient data and server-specific absolute paths.

## Runtime Boundary

The released experiment path is:

```text
dataset adapter
  -> released ToolClient.preprocess
  -> released ToolClient.plan
  -> released ToolClient.execute_plan
  -> phase1_contexts/<case>.json
  -> released ToolClient.generate_report
  -> default or KMVE
```

These are the same high-level runtime operations used by the LangGraph report workflow. The experiment code does not copy preprocessing, Planner, ReAct, medical-tool, or report-generation logic, and it does not import `/TAge_development` or any source tree outside `ReconstructionAgent_Release`.

This is the experiment implementation for the current release, not a byte-for-byte restoration of the earlier TAge development snapshot. The vendored preprocessing pipeline and Planner retain the historical logic. The released ReAct executor additionally contains OpenAI-compatible tool-call parsing, corrected tool schemas, and Planner-guided recovery for API/vLLM backbones. Those reliability fixes can change which tools run when the LLM fails to emit a valid tool call.

Formal batch runs are non-interactive: reaching Phase 1 execution is treated as the experiment equivalent of approving every generated plan. The plan is still saved in each context for inspection.

The static baseline changes only the controller:

```text
PreprocessingPipeline
  -> PlannerAgent(use_llm=False)
  -> StaticExecutorAgent
  -> the same medical tools
  -> the same released report profile
```

## Difference From Historical Prototype Scripts

The old scripts contained an experimental second stage that switched from the official GPT-OSS model to an Unsloth Base/LoRA report model. That branch is not part of the finalized ReconstructionAgent report method.

The release experiment therefore removes `--no-lora` and the old LoRA/RAG mode switches. Final report generation uses one of the versioned, plug-in profiles:

- `default`: default profile used for the historical InHouse and Center353 evaluation convention.
- `KMVE`: optional center-specific profile for USData/KMVE-style reports.

This makes the experiment evaluate the same report method shipped by the application, MCP workflow, REST API, and CLI.

## Recommended Direct Experiment Shape

Report-generation experiments default to `--tool-backend local`. Preprocessing, Planner, ReAct, medical tools, and Phase 1 JSON generation run directly in the batch process. You do not need to start `thyrgagent.gpu_service`, the Online backend, or the frontend.

Two GPT-OSS runtime modes are available:

| Mode | LLM process | Experiment option |
| --- | --- | --- |
| OpenAI-compatible | Separate vLLM process | `--llm-runtime openai_compatible` |
| Historical Transformers | Loaded inside the experiment process | `--llm-runtime transformers --transformers-model-path ...` |

Both modes use the same released preprocessing, Planner, ReAct executor, medical tools, Phase 1 schema, and report profiles. Only the GPT-OSS serving/loading mechanism changes.

### Mode A: OpenAI-compatible vLLM

GPT-OSS itself remains an independent vLLM OpenAI-compatible service. Start only the vLLM terminal from the root `启动说明2.md`, then configure the experiment process:

```bash
cd "$PROJECT_ROOT"
conda activate "$THYROID_ENV"

export THYRG_TOOL_BACKEND=local
export THYRG_MODEL_ROOT="$PROJECT_ROOT/model_weights"
export THYRG_TAGE_CONFIG_JSON="$PROJECT_ROOT/agent_config.json"

export THYRG_LLM_PROVIDER=openai_compatible
export THYRG_LLM_BASE_URL=http://127.0.0.1:8001/v1
export THYRG_LLM_MODEL=gpt-oss-20b
export THYRG_LLM_API_KEY=local-vllm

export TAGE_LLM_BACKEND=openai_compatible
export TAGE_LLM_BASE_URL=http://127.0.0.1:8001/v1
export TAGE_LLM_MODEL=gpt-oss-20b
export TAGE_LLM_API_KEY=local-vllm
```

Use HTTP mode only when deliberately sharing one long-running GPU Tool Service across multiple clients.

### Mode B: Historical In-process Transformers

This mode follows the original TAge Phase 1 lifecycle:

```text
AutoTokenizer.from_pretrained
AutoModelForCausalLM.from_pretrained(
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
-> one shared GPT-OSS instance for all Phase 1 cases
-> unload before deterministic template report generation
```

No vLLM terminal is required. The environment must provide a GPT-OSS-compatible Transformers version, `accelerate`, and `openai-harmony`:

```bash
conda activate "$THYROID_ENV"
python -m pip install -U "transformers>=4.55" accelerate openai-harmony
```

Avoid changing a validated medical-tool environment only for convenience. Prefer a cloned environment when its AutoGluon/Transformers constraints are sensitive.

Configure model and medical-tool paths:

```bash
cd "$PROJECT_ROOT"

export HF_HOME=/path/to/hf_cache
export THYRG_MODEL_ROOT="$PROJECT_ROOT/model_weights"
export THYRG_TAGE_CONFIG_JSON="$PROJECT_ROOT/agent_config.json"
export THYRG_TOOL_BACKEND=local
```

Run InHouse with the dedicated convenience entrypoint:

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.report_generation.run_inhouse_transformers \
  --transformers-model-path /path/to/openai-gpt-oss-20b-snapshot \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/ReportData_ROI \
  --output-dir experiments/report_generation/outputs/inhouse_transformers \
  --report-template-profile default \
  --max-cases 20
```

Equivalent convenience entrypoints are available for the other cohorts:

```text
python -m experiments.report_generation.run_usdata_transformers
python -m experiments.report_generation.run_center353_transformers
```

The regular dataset entrypoints also accept the explicit flags:

```text
--llm-runtime transformers
--transformers-model-path /path/to/model
```

The Transformers model and all medical vision models coexist in one process. Use an Ampere-or-newer GPU with sufficient memory; the historical configuration was designed for large-memory GPUs such as A800/H100 class devices.

## InHouse

```bash
python -m experiments.report_generation.run_inhouse \
  --tool-backend local \
  --llm-runtime openai_compatible \
  --test-set /path/to/test_set_single.json \
  --data-root /path/to/ReportData_ROI \
  --output-dir experiments/report_generation/outputs/inhouse_gpt_oss \
  --report-template-profile default
```

## USData / KMVE

Use `default` to retain the common historical TAge report convention:

```bash
python -m experiments.report_generation.run_usdata \
  --tool-backend local \
  --llm-runtime openai_compatible \
  --test-set /path/to/new_Thyroid2.json \
  --data-root /path/to/USData \
  --split test \
  --output-dir experiments/report_generation/outputs/usdata_pipeline4_gpt_oss \
  --report-template-profile default
```

To evaluate the center-specific KMVE report style, change only:

```bash
--report-template-profile KMVE
```

Optional label filtering is supported:

```bash
--label-filter 0 1 2
```

## Center353

The Center353 manifest stores Windows paths. Map its original root to the server data root:

```bash
python -m experiments.report_generation.run_center353 \
  --tool-backend local \
  --llm-runtime openai_compatible \
  --manifest /path/to/center353_159_manifest.csv \
  --local-raw-root 'D:\path\stored\in\manifest\[353]ReportData' \
  --server-raw-root /path/to/Center353ReportData \
  --output-dir experiments/report_generation/outputs/center353_gpt_oss \
  --report-template-profile default
```

## Static Rule-Controller Baseline

The static baseline runs the vendored medical tools in the current process and does not call GPT-OSS. Select one dataset and provide its dataset-specific arguments:

```bash
CUDA_VISIBLE_DEVICES=0 python -m experiments.report_generation.run_static_rule_controller_baseline \
  --dataset inhouse \
  --inhouse-test-set /path/to/test_set_single.json \
  --inhouse-data-root /path/to/ReportData_ROI \
  --output-dir experiments/report_generation/outputs/inhouse_static \
  --report-template-profile default
```

USData arguments:

```text
--dataset usdata
--usdata-test-set /path/to/new_Thyroid2.json
--usdata-data-root /path/to/USData
--usdata-split test
```

Center353 arguments:

```text
--dataset center353
--center353-manifest /path/to/center353_159_manifest.csv
--center353-server-raw-root /path/to/Center353ReportData
```

## Resume And Debugging

For targeted debugging, limit the number of cases explicitly:

```bash
--max-cases 2 --fail-fast
```

Resume missing Phase 1 cases while reusing completed contexts:

```bash
--resume
```

Regenerate reports from existing contexts without running GPU tools or the Planner/ReAct loop:

```bash
--skip-phase1 \
--phase1-contexts-dir /path/to/reference-run/phase1_contexts
```

This is useful for comparing `default` and `KMVE` against exactly the same tool outputs while writing each profile to a separate output directory.

## Compare With Historical Phase 1 Contexts

The comparator ignores server-specific paths and release-only metadata. It compares image-region/nodule flags, segmentation labels and scores, spacing, TIRADS features, gland caption and measurements, fused nodules, and lymph-node outputs.

```bash
python -m experiments.report_generation.compare_phase1 \
  --reference-dir /path/to/old_tage/phase1_contexts \
  --candidate-dir experiments/report_generation/outputs/inhouse_gpt_oss/phase1_contexts \
  --max-cases 20 \
  --output experiments/report_generation/outputs/inhouse_gpt_oss/phase1_comparison.json
```

LLM-controlled ReAct runs are not expected to be byte-identical unless they use the same model endpoint, decoding parameters, prompts, and tool-call parser. The comparison report identifies whether differences come from tool coverage, categorical predictions, or numeric model outputs.

## Outputs

Every run writes:

```text
<output-dir>/
├── phase1_contexts/<case_id>.json
├── phase1_failures.json
├── batch_results_<dataset>.json
├── generated_reports_thyrgagent_<dataset>.json
├── run_summary.json
├── progress.log
├── runtime_artifacts/
├── runtime_logs/
└── runtime_state/
```

Static baseline runs use the corresponding names:

```text
batch_results_static_rule_controller_<dataset>.json
generated_reports_static_rule_controller_<dataset>.json
```

`generated_reports_thyrgagent_<dataset>.json` contains the compact fields normally consumed by downstream report metrics:

```json
{
  "id": "case-id",
  "report_id": "case-id",
  "case_id": "case-id",
  "generated_report": "...",
  "ground_truth": "...",
  "model": "ThyRGAgent",
  "success": true
}
```

`batch_results_<dataset>.json` additionally records the controller mode, LLM model, report profile, retrieval debug payload, execution plan, tool status, and failures.
