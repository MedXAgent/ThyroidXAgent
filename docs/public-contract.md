# ThyroidXAgent Report Public Contract

This document freezes the first public contract for the reusable ThyroidXAgent report workflow. It covers the stable operations exposed by CLI/API/skill/MCP wrappers. It does not expose individual GPU model tools.

## Operations

```text
prepare_case_inputs(files, case_id?, session_id?, note?, overwrite=false)
start_case(image_dir | image_paths, case_id?, session_id?, overwrite=false, report_template_profile="default")
get_case(case_id)
get_status(case_id)
get_plan(case_id)
approve_plan(case_id)
get_report(case_id)
get_evidence(case_id)
```

MCP exposes the same operations as:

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

MCP can execute this contract in two modes:

- local mode: MCP calls `WorkflowService` in the same Python process.
- HTTP mode: MCP calls a deployed Workflow API through `WorkflowApiClient` by setting `THYRG_WORKFLOW_API_BASE_URL` or `--workflow-api-base-url`.

The Online adapter exposes a frontend/job-shaped facade over the same workflow:

```text
POST /api/jobs
GET  /api/jobs
GET  /api/jobs/{job_id}
GET  /api/jobs/{job_id}/events
POST /api/jobs/{job_id}/approve
GET  /api/jobs/{job_id}/result
```

The adapter stores job metadata and append-only events under the workflow data directory and delegates all medical report work to `WorkflowService`.

## Prepare Case Inputs

`POST /case-inputs`

This endpoint is intended for frontend/Online adapters. It accepts multipart image uploads and stores them under the workflow data directory, returning stable local `image_paths` that can be passed to `POST /cases`.

Form fields:

- `files`: one or more image files.
- `case_id`: optional caller-provided case identifier.
- `session_id`: optional caller session identifier. Defaults to `api-session`.
- `note`: optional user note, preserved in the response for adapter use.
- `overwrite`: defaults to `false`.

Example response:

```json
{
  "session_id": "s1",
  "case_id": "case-upload",
  "image_paths": ["/path/to/state/uploads/case-upload/001-a.png"],
  "note": "neck ultrasound"
}
```

## Start Case

`POST /cases`

Input must provide exactly one of:

- `image_dir`: a directory containing image files.
- `image_paths`: explicit image paths.

Optional fields:

- `case_id`: caller-provided case identifier. If omitted, the API generates one.
- `session_id`: caller session identifier. Defaults to `api-session`.
- `overwrite`: defaults to `false`.
- `report_template_profile`: optional case-scoped phase-to-report profile. Defaults to `default`; `KMVE` selects the KMVE reporting style, and the name of an imported profile selects that profile (see [Importing a Report Corpus](demo/README.md#importing-a-report-corpus)).

If `case_id` already exists and `overwrite=false`, the API returns `409 case_already_exists`.

The selected report profile is immutable after case creation and affects only final report retrieval/assembly. Preprocessing, planning, GPU tools, evidence, and approval are shared.

## Resume Case

`POST /cases/{case_id}/resume`

Current first-stage workflow supports plan approval through:

```json
{"action": "approve", "node": "confirm_plan"}
```

If a case has no pending human action, the API returns `409 no_pending_human_action`. This prevents repeated approval from rerunning expensive GPU tools accidentally.

## Status

`GET /cases/{case_id}/status`

This endpoint returns a compact polling payload for frontend adapters:

```json
{
  "case_id": "case-001",
  "status": "awaiting_human",
  "pending_human_action": "confirm_plan",
  "has_report": false,
  "warnings_count": 0,
  "tool_result_keys": []
}
```

## Error Envelope

FastAPI business errors use this envelope:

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

MCP business errors use:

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

Current error codes:

- `missing_case_images`: request did not provide exactly one of `image_dir` or `image_paths`.
- `missing_upload_files`: upload request did not include any files.
- `unsupported_upload_file`: upload file extension is not one of the supported image extensions.
- `case_input_already_exists`: uploaded inputs already exist for the requested `case_id` and `overwrite` is false.
- `image_dir_not_found`: requested image directory does not exist.
- `no_image_files`: image directory contains no supported image files.
- `case_already_exists`: requested `case_id` already exists and `overwrite` is false.
- `unsupported_report_template_profile`: `report_template_profile` names a profile that does not exist or is not installed.
- `case_not_found`: requested case does not exist.
- `no_pending_human_action`: caller tried to resume a case that has no pending human action.
- `unsupported_workflow_mode`: Online adapter received a workflow mode that is not mapped to ThyroidXAgent report generation.
- `online_job_not_found`: Online adapter could not find the requested job id.
- `job_not_finalized`: Online adapter result was requested before the workflow produced a report.

## LLM Tool Calls

OpenAI-compatible DeepSeek responses are normalized before execution. Supported tool-call forms:

- JSON `tool_calls`.
- Text-form Harmony blocks such as `[channel=commentary recipient=functions.gland_measure]`.

Planner-guided recovery remains as the final fallback when no tool call can be parsed.
