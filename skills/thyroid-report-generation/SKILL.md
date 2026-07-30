---
name: thyroid-report-generation
description: Generate an auditable thyroid ultrasound report from a case-level image directory using the local ThyroidXAgent workflow runtime and GPU tool backend.
---

# Thyroid Report Generation

Use this skill when a user asks to generate, inspect, resume, or export a thyroid ultrasound report from a directory of case images.

## Runtime

This skill requires the local `ThyroidXAgent` project. Prefer the Workflow MCP server for agent-facing integrations. CLI, FastAPI, and Python wrappers remain supported fallbacks around the same `ThyRGGraphRuntime`.

Use runtime entrypoints in this order:

1. Workflow MCP over a remote Workflow API (`THYRG_WORKFLOW_API_BASE_URL`) for agent-facing integrations.
2. Workflow API directly for services, frontends, and deployable callers.
3. Online adapter for browser-based chat and report review.
4. CLI for local smoke tests, replay exports, and one-off validation.
5. Direct Python `WorkflowService` only for tests or controlled internal scripts.

Required runtime assets:

- `ThyroidXAgent/agent_config.json`
- `ThyroidXAgent/model_weights/`
- A configured tool backend through `THYRG_TOOL_BACKEND`

Supported backends:

- `mock`: deterministic development outputs.
- `replay`: previously saved tool outputs.
- `local`: migrated TAge GPU tools through `LocalToolClient`.
- `http`: GPU tool service backend through `HttpToolClient`.

## Environment

Set these variables before running the real local backend:

```bash
export THYRG_TOOL_BACKEND=local
export THYRG_TAGE_CONFIG_JSON=/path/to/ThyroidXAgent/agent_config.json
export THYRG_MODEL_ROOT=/path/to/ThyroidXAgent/model_weights
export THYRG_DATA_DIR=/path/to/ThyroidXAgent/.thyrgagent/state
export THYRG_ARTIFACT_DIR=/path/to/ThyroidXAgent/.thyrgagent/artifacts
export THYRG_LLM_PROVIDER=deepseek
export THYRG_LLM_BASE_URL=https://api.deepseek.com
export THYRG_LLM_MODEL=deepseek-chat
export THYRG_LLM_API_KEY=<local secret>
```

If the legacy TAge runtime does not receive explicit `TAGE_LLM_*` variables, `TAgeRuntime` maps the `THYRG_LLM_*` variables into OpenAI-compatible TAge settings.

## Operations

Use the public runtime contract:

- `prepare_case_inputs(files | source_paths, case_id?, session_id?, note?, overwrite=false)`
- `start_case(image_dir | image_paths, case_id?, session_id?, overwrite=false, report_template_profile="default")`
- `get_case(case_id)`
- `get_status(case_id)`
- `get_plan(case_id)`
- `approve_plan(case_id)`
- `get_report(case_id)`
- `get_evidence(case_id)`

Workflow MCP exposes these operations as:

- `thyrg_prepare_case_inputs`
- `thyrg_start_case`
- `thyrg_get_case`
- `thyrg_get_status`
- `thyrg_get_plan`
- `thyrg_approve_plan`
- `thyrg_get_report`
- `thyrg_get_evidence`

The API accepts exactly one image input form for `start_case`: `image_dir` or `image_paths`.
For frontend or Online-style upload flows, first call `POST /case-inputs` to store multipart image uploads and receive stable `image_paths`, then call `POST /cases`.
For MCP flows, call `thyrg_prepare_case_inputs` with local `source_paths` to copy files into the workflow data directory and receive stable `image_paths`, then call `thyrg_start_case`.
If a supplied `case_id` already exists, `overwrite=true` is required to replace it.
Repeated approval is rejected when a case has no pending human action.

Report template selection is case-scoped and only affects the final structured-evidence-to-report stage. Supported profiles are:

- `default`: report profile used for SMU-HMC and ZJH-TS, with nodule bank v6, clause-level impression retrieval, and a whole-impression fallback.
- `KMVE`: optional KMVE report profile with its independent tokenizer and bank schema.

Do not switch profiles after a case has started. Do not assume the two profiles share placeholders or report structure.

Business errors use this envelope:

```json
{
  "detail": {
    "error": {
      "code": "case_not_found",
      "message": "case not found: case-001",
      "case_id": "case-001"
    }
  }
}
```

MCP tool errors use `{"ok": false, "error": {...}}` with the same error codes plus `status_code`.

Do not bypass this contract by calling low-level segmentation, measurement, caption, classification, or fusion tools directly from a skill. Those tools are implementation details behind `ThyRGGraphRuntime` and `ToolClient`.

## MCP

For agent-facing use, launch the Workflow MCP server:

```bash
cd /path/to/ThyroidXAgent
python -m thyrgagent.mcp_server --transport stdio --tool-backend mock --data-dir .thyrgagent/mcp
```

For deployable integrations, prefer remote Workflow API mode. Start `thyrgagent.api` separately, then launch MCP as a thin wrapper:

```bash
export THYRG_WORKFLOW_API_BASE_URL=http://127.0.0.1:8787
python -m thyrgagent.mcp_server --transport stdio
```

`THYRG_MCP_WORKFLOW_BASE_URL` is accepted as a backward-compatible alias.

For replay testing from a completed real case:

```bash
python -m thyrgagent.cli export-replay \
  --case-dir .thyrgagent/state/cases/case-039-mcp-test \
  --output-dir .thyrgagent/replay/case-039-mcp-test

python -m thyrgagent.mcp_server \
  --transport stdio \
  --tool-backend replay \
  --replay-dir .thyrgagent/replay/case-039-mcp-test \
  --data-dir .thyrgagent/mcp-replay
```

For local GPU execution, set the local backend environment variables first, then use:

```bash
CUDA_VISIBLE_DEVICES=4 python -m thyrgagent.mcp_server --transport stdio --tool-backend local --data-dir .thyrgagent/mcp
```

The MCP server must not bypass `get_evidence` and must not call low-level GPU tools directly.
Use `thyrg_get_status` for polling case progress instead of repeatedly fetching full case state.

For an HTTP-separated GPU service, start `python -m thyrgagent.gpu_service` first and point MCP/CLI at it with:

```bash
export THYRG_TOOL_BACKEND=http
export THYRG_HTTP_TOOL_BASE_URL=http://127.0.0.1:8766
```

## CLI

```bash
cd /path/to/ThyroidXAgent
CUDA_VISIBLE_DEVICES=6 python -m thyrgagent.cli \
  --tool-backend local \
  --data-dir .thyrgagent/state \
  run-case \
  --case-id case-039-report-01 \
  --image-dir /path/to/case \
  --report-template-profile default \
  --auto-approve
```

Export a completed case as a replay fixture:

```bash
python -m thyrgagent.cli export-replay \
  --case-dir .thyrgagent/state/cases/<case_id> \
  --output-dir .thyrgagent/replay/<case_id>
```

Run through an HTTP GPU tool service:

```bash
python -m thyrgagent.cli \
  --tool-backend http \
  --http-tool-base-url http://127.0.0.1:8766 \
  --data-dir .thyrgagent/http-cli \
  run-case \
  --case-id case-039-http \
  --image-dir /path/to/case \
  --auto-approve
```

## Debug App

For human inspection during development, launch:

```bash
cd /path/to/ThyroidXAgent
python -m thyrgagent.app --tool-backend mock --data-dir .thyrgagent/debug-app --host 0.0.0.0 --port 8585
```

This app is for debugging and demonstration. Agent-facing integrations should use the public workflow contract and Workflow MCP tools.
For Online-style frontend integration, follow the MedRAX pattern of turning uploads into server-side file paths, but use the ThyroidXAgent Workflow API `POST /case-inputs` rather than sending image paths directly to low-level tools.

## Online Review App

For browser-based review, use the Online adapter:

```bash
uvicorn thyrgagent.online_adapter:app --host 0.0.0.0 --port 8788
```

and the React frontend under `online_frontend/`:

```bash
npm run dev -- --port 5174
```

For real GPU-backed browser runs, start the GPU Tool Service first and set:

```bash
export THYRG_TOOL_BACKEND=http
export THYRG_HTTP_TOOL_BASE_URL=http://127.0.0.1:8766
```

The Online review page is a human-facing artifact viewer. A completed report should be reviewed together with:

- input image thumbnails;
- diagnostic plan;
- tool output sections;
- highlighted report fields;
- inline report edits made by the reviewer;
- evidence trace.

Mock mode is only a UI and contract smoke path. It does not prove DeepSeek, TAgeRuntime, or GPU model execution.

## Safety Rules

- Do not invent image findings.
- Do not generate a final report before the workflow has produced structured facts or explicit warnings.
- Do not change diagnostic facts during wording revision unless the user provides a logged human correction.
- Treat GPU tool failures as warnings or errors, not as missing details to supply with language-model guesses.
- Keep case state isolated by `case_id`.
- Do not present `report_final` alone as sufficient evidence. Pair it with `get_evidence` or `report_data` from the Online adapter.

## Outputs

A completed case should expose:

- `state.json`: full workflow state.
- `inputs/manifest.json`: input image paths.
- `tool_calls.jsonl`: workflow and tool-call events.
- `evidence_trace.jsonl`: evidence supporting report content.
- `report.txt`: final report text.
