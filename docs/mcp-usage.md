# ThyroidXAgent Workflow MCP Usage

The Workflow MCP server exposes the high-level report-generation contract. It does not expose individual GPU model tools and does not duplicate planner, executor, or report-generation logic.

## Recommended Integration Order

Prefer integrations in this order:

1. Workflow MCP over remote Workflow API.
2. Workflow API directly.
3. CLI for local smoke tests and replay exports.
4. Direct Python `WorkflowService` only for tests or tightly controlled internal scripts.

Do not make MCP call low-level segmentation, measurement, classification, or caption tools directly. The public MCP layer should remain a workflow wrapper:

```text
MCP client
-> thyrg_* workflow tool
-> Workflow API or WorkflowService
-> ThyRGGraphRuntime
-> HttpToolClient / LocalToolClient / ReplayToolClient
```

For browser users, use the Online adapter and frontend rather than MCP. MCP is for agent-facing clients such as Codex, Claude, Cursor, or another orchestrator.

## Tools

```text
thyrg_prepare_case_inputs
thyrg_start_case
thyrg_get_case
thyrg_get_status
thyrg_get_plan
thyrg_approve_plan
thyrg_get_report
thyrg_get_evidence
```

Each tool returns:

```json
{"ok": true}
```

or:

```json
{
  "ok": false,
  "error": {
    "code": "case_not_found",
    "message": "case not found: case-001",
    "case_id": "case-001",
    "status_code": 404
  }
}
```

`thyrg_prepare_case_inputs` is the MCP equivalent of the frontend upload preparation step. It accepts local `source_paths`, copies them into the workflow data directory, and returns stable `image_paths` for `thyrg_start_case`. It does not accept raw multipart bytes; browser uploads should use the FastAPI `POST /case-inputs` endpoint.

`thyrg_start_case` accepts optional `report_template_profile`. Omit it for default `default`, or set `KMVE` for the finalized KMVE old style. This selection changes only final phase-to-report generation.

## Mock Launch

```bash
cd /path/to/ThyroidXAgent
conda activate thyroid_full

export HOME=/path/to/workspace
export HF_HOME=/path/to/workspace/hf_cache
export TMPDIR=/path/to/workspace/tmp
export PIP_CACHE_DIR=/path/to/workspace/pip_cache

python -m thyrgagent.mcp_server --transport stdio --tool-backend mock --data-dir .thyrgagent/mcp
```

## Replay Launch

Export a replay fixture from a completed real case:

```bash
python -m thyrgagent.cli export-replay \
  --case-dir .thyrgagent/state/cases/case-039-mcp-test \
  --output-dir .thyrgagent/replay/case-039-mcp-test
```

Then launch MCP without GPU or LLM calls:

```bash
python -m thyrgagent.mcp_server \
  --transport stdio \
  --tool-backend replay \
  --replay-dir .thyrgagent/replay/case-039-mcp-test \
  --data-dir .thyrgagent/mcp-replay
```

## HTTP Tool Backend Launch

Start the GPU Tool Service first, then point MCP at it:

```bash
python -m thyrgagent.mcp_server \
  --transport stdio \
  --tool-backend http \
  --http-tool-base-url http://127.0.0.1:8766 \
  --data-dir .thyrgagent/mcp-http
```

See `docs/http-tool-backend.md` for the GPU service launch command.

## Remote Workflow API Launch

For deployable MCP usage, prefer putting the Workflow API between MCP and the runtime. In this mode the MCP process does not import the graph runtime or model stack; it calls the public HTTP workflow contract through `WorkflowApiClient`.

This is the preferred production-like MCP shape:

```text
Codex / Claude / Cursor
-> ThyroidXAgent Workflow MCP
-> thyrgagent.api
-> ThyRGGraphRuntime
-> HttpToolClient
-> GPU Tool Service
-> TAgeRuntime + model_weights
```

Start the Workflow API, usually with an HTTP GPU Tool Service backend:

```bash
cd /path/to/ThyroidXAgent
conda activate thyroid_full

export HOME=/path/to/workspace
export HF_HOME=/path/to/workspace/hf_cache
export TMPDIR=/path/to/workspace/tmp
export PIP_CACHE_DIR=/path/to/workspace/pip_cache

export THYRG_TOOL_BACKEND=http
export THYRG_HTTP_TOOL_BASE_URL=http://127.0.0.1:8766
export THYRG_DATA_DIR=.thyrgagent/workflow-api

uvicorn thyrgagent.api:app --host 0.0.0.0 --port 8787
```

Then launch MCP as a thin wrapper over that Workflow API:

```bash
python -m thyrgagent.mcp_server \
  --transport stdio \
  --workflow-api-base-url http://127.0.0.1:8787
```

The equivalent environment variables are:

```bash
export THYRG_WORKFLOW_API_BASE_URL=http://127.0.0.1:8787
# Backward-compatible alias:
export THYRG_MCP_WORKFLOW_BASE_URL=http://127.0.0.1:8787
```

When `workflow_api_base_url` is set, MCP ignores local `--tool-backend` runtime wiring and delegates workflow operations to the remote API.

## Local GPU Launch

```bash
cd /path/to/ThyroidXAgent
conda activate thyroid_full

export HOME=/path/to/workspace
export HF_HOME=/path/to/workspace/hf_cache
export TMPDIR=/path/to/workspace/tmp
export PIP_CACHE_DIR=/path/to/workspace/pip_cache

export THYRG_TOOL_BACKEND=local
export THYRG_TAGE_CONFIG_JSON=/path/to/ThyroidXAgent/agent_config.json
export THYRG_MODEL_ROOT=/path/to/ThyroidXAgent/model_weights
export THYRG_LLM_PROVIDER=deepseek
export THYRG_LLM_BASE_URL=https://api.deepseek.com
export THYRG_LLM_MODEL=deepseek-chat
export THYRG_LLM_API_KEY=<local secret>

CUDA_VISIBLE_DEVICES=4 python -m thyrgagent.mcp_server --transport stdio --tool-backend local --data-dir .thyrgagent/mcp
```

For HTTP-style MCP transports, use:

```bash
python -m thyrgagent.mcp_server --transport streamable-http --host 0.0.0.0 --port 8765 --tool-backend mock --data-dir .thyrgagent/mcp
```

## Layering Rule

MCP is a wrapper over the public workflow contract:

```text
MCP tool call
-> WorkflowService or WorkflowApiClient
-> ThyRGGraphRuntime
-> ToolClient
-> LocalToolClient / ReplayToolClient / MockToolClient
```

Do not call low-level segmentation, classification, caption, or measurement tools directly from MCP unless a later design explicitly introduces a separate low-level model-tool interface.

Always retrieve evidence through `thyrg_get_evidence` or the API equivalent before presenting a generated report as complete. The report text alone is not the full artifact; reviewers need the plan, tool outputs, and evidence trace.
