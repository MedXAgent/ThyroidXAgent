"""Online-style FastAPI adapter backed by the shared ThyRG workflow service."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .agent.context import AgentContextAssembler
from .agent.graph import OuterAgentRuntime
from .agent.memory import ConversationStore
from .agent.runs import AgentRunManager, AgentRunStore, TERMINAL_RUN_STATUSES
from .config import Settings, load_settings
from .llm import LLMClient
from .nodule_analysis import NoduleAnalysisService
from .online_jobs import OnlineJobError, OnlineJobRunner
from .perception import ImagePerceptionService
from .report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE, list_report_template_profiles
from .runtime import build_graph_runtime
from .session_files import SessionFileStore
from .workflow_service import WorkflowError, WorkflowService
from .video_inputs import VideoInputService


SUPPORTED_WORKFLOW_MODES = {"report", "auto", "thyroid_report", "thyroid-report"}


class ApproveJobRequest(BaseModel):
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SelectedFileContext(BaseModel):
    file_id: str | None = None
    name: str
    original_name: str | None = None
    size: int = 0
    content_type: str = "application/octet-stream"
    sha256: str | None = None
    image_valid: bool | None = None
    video_valid: bool | None = None
    media_type: str | None = None
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    format: str | None = None
    fps: float | None = None
    frame_count: int | None = None
    duration_seconds: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    session_id: str = "online-workbench"
    message: str = Field(min_length=1)
    active_job_id: str | None = None
    active_case_id: str | None = None
    selected_files: list[SelectedFileContext] = Field(default_factory=list)


class OnlineAdapterError(Exception):
    def __init__(self, status_code: int, code: str, message: str, case_id: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.case_id = case_id

    def as_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "case_id": self.case_id}}


def create_online_app(
    settings: Settings | None = None,
    service: WorkflowService | None = None,
    agent_runtime: OuterAgentRuntime | None = None,
    file_store: SessionFileStore | None = None,
    run_manager: AgentRunManager | None = None,
) -> FastAPI:
    """Create an Online-compatible API surface without duplicating workflow logic."""

    settings = settings or load_settings()
    service = service or WorkflowService(build_graph_runtime(settings))
    runner = OnlineJobRunner(settings.data_dir / "online_jobs")
    file_store = file_store or SessionFileStore(settings.data_dir / "session_files")
    perception = ImagePerceptionService(
        tools=service.runtime.tools,
        root=settings.data_dir / "perception",
    )
    agent_runtime = agent_runtime or OuterAgentRuntime(
        llm=LLMClient(settings),
        memory=ConversationStore(settings.data_dir / "conversations"),
        context=AgentContextAssembler(service=service, runner=runner, file_store=file_store),
        perception=perception,
        nodule_analysis=NoduleAnalysisService(
            tools=service.runtime.tools,
            perception=perception,
            root=settings.data_dir / "nodule_analysis",
        ),
        video_inputs=VideoInputService(
            tools=service.runtime.tools,
            file_store=file_store,
            root=settings.data_dir / "video_inputs",
            sample_step=settings.video_sample_step,
            confidence_threshold=settings.video_confidence_threshold,
            max_frames_per_group=settings.video_max_frames_per_group,
        ),
    )
    run_manager = run_manager or AgentRunManager(
        runtime=agent_runtime,
        store=AgentRunStore(settings.data_dir / "agent_runs"),
    )
    app = FastAPI(title="ThyroidXAgent Online Adapter")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "adapter": "online",
            "backend": service.runtime.backend_name,
            "conversation_backend": agent_runtime.backend_name,
            "llm_configured": bool(settings.llm_api_key),
            "agent_event_stream": "sse",
        }

    @app.get("/api/report-template-profiles")
    async def report_template_profiles():
        return {"default": DEFAULT_REPORT_TEMPLATE_PROFILE, "profiles": list_report_template_profiles()}

    # Experimental: build a template profile from an uploaded report corpus (thyrgagent.template_builder).
    from .report_profiles import user_report_profile_root
    from .template_builder.jobs import TemplateBuildError, TemplateBuildJobs, builder_settings

    template_builds = TemplateBuildJobs(settings.data_dir / "template_builds", user_report_profile_root())

    @app.get("/api/template-banks/settings")
    async def import_report_corpus_settings():
        return builder_settings()

    @app.post("/api/template-banks/import")
    async def import_report_corpus(
        file: UploadFile = File(...),
        name: str = Form(...),
        label: str = Form(""),
        center_scope: str = Form(""),
    ):
        try:
            return template_builds.start(file.filename or "", await file.read(), name=name, label=label, center_scope=center_scope)
        except TemplateBuildError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/template-banks/import/{job_id}")
    async def import_report_corpus_status(job_id: str):
        try:
            return template_builds.status(job_id)
        except TemplateBuildError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/session-files/{session_id}")
    async def stage_session_files(session_id: str, files: list[UploadFile] = File(...)):
        try:
            uploaded = [
                (file.filename or "upload", await file.read(), file.content_type or "application/octet-stream")
                for file in files
            ]
            return {"session_id": session_id, "files": file_store.stage_files(session_id, uploaded)}
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_session_files", "message": str(exc), "case_id": None}},
            ) from exc

    @app.get("/api/session-files/{session_id}")
    async def list_session_files(session_id: str):
        try:
            return {"session_id": session_id, "files": file_store.list_files(session_id)}
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_session_id", "message": str(exc), "case_id": None}},
            ) from exc

    @app.post("/api/agent/runs")
    async def create_agent_run(request: ChatRequest):
        try:
            return run_manager.start_run(
                session_id=request.session_id,
                message=request.message,
                selected_files=[item.model_dump() for item in request.selected_files],
                active_job_id=request.active_job_id,
                active_case_id=request.active_case_id,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_agent_run", "message": str(exc), "case_id": None}},
            ) from exc

    @app.get("/api/agent/runs")
    async def list_agent_runs(session_id: str | None = None):
        return {"runs": run_manager.store.list_runs(session_id)}

    @app.get("/api/agent/runs/{run_id}")
    async def get_agent_run(run_id: str):
        try:
            return run_manager.store.get_run(run_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "agent_run_not_found", "message": str(exc), "case_id": None}},
            ) from exc

    @app.get("/api/agent/runs/{run_id}/events/history")
    async def get_agent_run_event_history(run_id: str, after: int = Query(0, ge=0)):
        try:
            return {"run_id": run_id, "events": run_manager.store.get_events(run_id, after)}
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "agent_run_not_found", "message": str(exc), "case_id": None}},
            ) from exc

    @app.get("/api/agent/runs/{run_id}/events")
    async def stream_agent_run_events(
        run_id: str,
        request: Request,
        after: int = Query(0, ge=0),
    ):
        try:
            run_manager.store.get_run(run_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "agent_run_not_found", "message": str(exc), "case_id": None}},
            ) from exc
        last_event_id = request.headers.get("last-event-id")
        if last_event_id and last_event_id.isdigit():
            after = max(after, int(last_event_id))

        async def event_stream():
            cursor = after
            idle_ticks = 0
            while True:
                if await request.is_disconnected():
                    break
                pending = run_manager.store.get_events(run_id, cursor)
                for event in pending:
                    cursor = int(event["sequence"])
                    yield f"id: {cursor}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                run = run_manager.store.get_run(run_id)
                if run.get("status") in TERMINAL_RUN_STATUSES and cursor >= int(run.get("last_sequence") or 0):
                    break
                if not pending:
                    idle_ticks += 1
                    if idle_ticks >= 100:
                        idle_ticks = 0
                        yield ": heartbeat\n\n"
                else:
                    idle_ticks = 0
                await asyncio.sleep(0.1)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/chat")
    async def chat(request: ChatRequest):
        try:
            return agent_runtime.invoke(
                session_id=request.session_id,
                message=request.message,
                selected_files=[item.model_dump() for item in request.selected_files],
                active_job_id=request.active_job_id,
                active_case_id=request.active_case_id,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_chat_request", "message": str(exc), "case_id": None}},
            ) from exc

    @app.get("/api/chat/{session_id}")
    async def get_chat_history(session_id: str):
        try:
            return agent_runtime.get_conversation(session_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "invalid_session_id", "message": str(exc), "case_id": None}},
            ) from exc

    @app.post("/api/jobs")
    async def create_job(
        session_id: str = Form("online-session"),
        case_id: str | None = Form(None),
        prompt: str = Form(""),
        workflow_mode: str = Form("report"),
        auto_approve: bool = Form(False),
        overwrite: bool = Form(False),
        report_template_profile: str = Form(DEFAULT_REPORT_TEMPLATE_PROFILE),
        staged_file_ids: str = Form("[]"),
        files: list[UploadFile] | None = File(None),
    ):
        try:
            normalized_mode = _normalize_workflow_mode(workflow_mode)
            normalized_profile = next(
                (
                    item["name"]
                    for item in list_report_template_profiles()
                    if item["name"] == report_template_profile and item["installed"]
                ),
                None,
            )
            if normalized_profile is None:
                raise OnlineAdapterError(
                    400,
                    "unsupported_report_template_profile",
                    f"unsupported or unavailable report template profile: {report_template_profile}",
                )
            uploaded = [(file.filename or "upload", await file.read()) for file in (files or [])]
            if not uploaded:
                try:
                    requested_ids = json.loads(staged_file_ids or "[]")
                except json.JSONDecodeError as exc:
                    raise OnlineAdapterError(400, "invalid_staged_file_ids", "staged_file_ids must be JSON") from exc
                if not isinstance(requested_ids, list):
                    raise OnlineAdapterError(400, "invalid_staged_file_ids", "staged_file_ids must be a list")
                staged = file_store.resolve_files(session_id, [str(item) for item in requested_ids])
                if requested_ids and len(staged) != len(set(requested_ids)):
                    raise OnlineAdapterError(400, "staged_file_not_found", "one or more staged files were not found")
                uploaded = [
                    (str(item.get("name") or "upload"), Path(str(item["stored_path"])).read_bytes())
                    for item in staged
                ]
            if not uploaded:
                raise OnlineAdapterError(400, "missing_upload_files", "Provide at least one image file")
            prepared = service.prepare_case_inputs(
                session_id=session_id,
                case_id=case_id,
                files=uploaded,
                note=prompt,
                overwrite=overwrite,
            )
            job = runner.create_job(
                session_id=prepared["session_id"],
                case_id=prepared["case_id"],
                workflow_mode=normalized_mode,
                prompt=prompt,
                image_paths=list(prepared["image_paths"]),
                report_template_profile=normalized_profile,
            )
            prepared["report_template_profile"] = normalized_profile
            runner.run_background(lambda: _start_case_worker(runner, service, job["job_id"], prepared, overwrite, auto_approve))
            return _job_payload(job)
        except WorkflowError as exc:
            raise _contract_error(exc) from exc
        except OnlineAdapterError as exc:
            raise _adapter_error(exc) from exc
        except OnlineJobError as exc:
            raise _adapter_error(exc) from exc

    @app.get("/api/jobs")
    async def list_jobs():
        return {"jobs": [_job_payload(job) for job in runner.list_jobs()]}

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str):
        try:
            return _job_payload(runner.get_job(job_id))
        except OnlineJobError as exc:
            raise _adapter_error(exc) from exc

    @app.get("/api/jobs/{job_id}/events")
    async def get_job_events(job_id: str):
        try:
            return {"job_id": job_id, "events": runner.get_events(job_id)}
        except OnlineJobError as exc:
            raise _adapter_error(exc) from exc

    @app.get("/api/jobs/{job_id}/events/stream")
    async def stream_job_events(
        job_id: str,
        request: Request,
        after: int = Query(0, ge=0),
    ):
        try:
            runner.get_job(job_id)
        except OnlineJobError as exc:
            raise _adapter_error(exc) from exc
        last_event_id = request.headers.get("last-event-id")
        if last_event_id and last_event_id.isdigit():
            after = max(after, int(last_event_id))

        async def event_stream():
            cursor = after
            idle_ticks = 0
            while True:
                if await request.is_disconnected():
                    break
                all_events = runner.get_events(job_id)
                pending = all_events[cursor:]
                for index, event in enumerate(pending, start=cursor + 1):
                    cursor = index
                    payload = {**event, "sequence": index}
                    yield f"id: {index}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                job = runner.get_job(job_id)
                terminal_stage_seen = any(
                    event.get("stage") in {"report", "error"} for event in all_events
                )
                if (
                    job.get("status") in {"finalized", "failed"}
                    and terminal_stage_seen
                    and cursor >= len(all_events)
                ) or (job.get("status") == "cancelled" and cursor >= len(all_events)):
                    break
                if not pending:
                    idle_ticks += 1
                    if idle_ticks >= 100:
                        idle_ticks = 0
                        yield ": heartbeat\n\n"
                else:
                    idle_ticks = 0
                await asyncio.sleep(0.1)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/approve")
    async def approve_job(job_id: str, request: ApproveJobRequest | None = None):
        try:
            job = runner.get_job(job_id)
            request = request or ApproveJobRequest()
            updated = runner.update_job(job_id, status="running", stage="approve", error=None)
            runner.append_event(job_id, stage="approve", level="info", message="Plan approved; report workflow running")
            runner.run_background(lambda: _approve_worker(runner, service, job_id, job["case_id"], request.reason))
            return _job_payload(updated)
        except OnlineJobError as exc:
            raise _adapter_error(exc) from exc

    @app.get("/api/jobs/{job_id}/result")
    async def get_job_result(job_id: str):
        try:
            job = runner.get_job(job_id)
            if not job.get("has_report"):
                raise OnlineAdapterError(
                    409,
                    "job_not_finalized",
                    "job has no finalized report yet",
                    case_id=job["case_id"],
                )
            report = service.get_report(job["case_id"])
            evidence = service.get_evidence(job["case_id"])
            case_state = service.get_case(job["case_id"])
            report_data = _review_report_data(job, case_state, report, evidence)
            return {
                **_job_payload(job),
                "report_final": report["report_final"],
                "warnings": report["warnings"],
                "evidence_trace": report["evidence_trace"],
                "tool_result_keys": evidence["tool_result_keys"],
                "report_data": report_data,
            }
        except WorkflowError as exc:
            raise _contract_error(exc) from exc
        except OnlineAdapterError as exc:
            raise _adapter_error(exc) from exc
        except OnlineJobError as exc:
            raise _adapter_error(exc) from exc

    @app.get("/api/files")
    async def get_file(path: str = Query(..., min_length=1)):
        try:
            file_path = _resolve_public_file(path, settings.data_dir)
            return Response(content=file_path.read_bytes(), media_type=_image_media_type(file_path))
        except OnlineAdapterError as exc:
            raise _adapter_error(exc) from exc

    return app


def _normalize_workflow_mode(workflow_mode: str) -> str:
    mode = (workflow_mode or "report").strip().lower()
    if mode not in SUPPORTED_WORKFLOW_MODES:
        raise OnlineAdapterError(
            400,
            "unsupported_workflow_mode",
            f"unsupported workflow mode: {workflow_mode}",
        )
    if mode in {"thyroid_report", "thyroid-report"}:
        return "report"
    return mode


def _job_payload(
    job: dict[str, Any],
) -> dict[str, Any]:
    image_paths = list(job.get("image_paths") or [])
    return {
        "job_id": job["job_id"],
        "case_id": job["case_id"],
        "session_id": job["session_id"],
        "workflow_mode": job["workflow_mode"],
        "report_template_profile": job.get("report_template_profile", DEFAULT_REPORT_TEMPLATE_PROFILE),
        "status": job.get("status"),
        "stage": job.get("stage"),
        "pending_human_action": job.get("pending_human_action"),
        "has_report": job.get("has_report", False),
        "warnings_count": job.get("warnings_count", 0),
        "tool_result_keys": job.get("tool_result_keys", []),
        "input_count": len(image_paths),
        "image_paths": image_paths,
        "case_status": job.get("status"),
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
        "error": job.get("error"),
    }


def _review_report_data(
    job: dict[str, Any],
    case_state: dict[str, Any],
    report: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    tool_results = case_state.get("tool_results") or {}
    image_infos = case_state.get("image_infos") or tool_results.get("image_infos") or {}
    return {
        "case_id": job["case_id"],
        "job_id": job["job_id"],
        "session_id": job["session_id"],
        "workflow_type": "report",
        "report_template_profile": case_state.get("report_template_profile", DEFAULT_REPORT_TEMPLATE_PROFILE),
        "summary": {
            "workflow_type": "report",
            "status": case_state.get("status") or job.get("status"),
            "warnings_count": len(report.get("warnings") or []),
            "tool_result_keys": evidence.get("tool_result_keys") or [],
            "report_template_profile": case_state.get("report_template_profile", DEFAULT_REPORT_TEMPLATE_PROFILE),
        },
        "report": report.get("report_final", ""),
        "report_final": report.get("report_final", ""),
        "warnings": report.get("warnings", []),
        "evidence_trace": report.get("evidence_trace", []),
        "input_images": case_state.get("input_images") or job.get("image_paths") or [],
        "image_infos": image_infos,
        "execution_plan": case_state.get("diagnostic_plan") or {},
        "tool_results": tool_results,
        "spacing_results": _tool_value(tool_results, "spacing_results", "spacing_predict", default=[]),
        "segment_results": _tool_value(tool_results, "segment_results", "nodule_segment", default=[]),
        "classification_results": _tool_value(tool_results, "classification_results", "tirads_classifier", default=[]),
        "nkl_results": _tool_value(tool_results, "nkl_results", "nkl_detector", default=[]),
        "gland_caption": _tool_value(tool_results, "gland_caption", default={}),
        "gland_measure_result": _tool_value(tool_results, "gland_measure_result", "gland_measure", default={}),
        "fusion_result": _tool_value(tool_results, "fusion_result", "nodule_fusion", default={}),
        "report_generation_debug": _tool_value(tool_results, "report_generation_debug", default={}),
    }


def _tool_value(tool_results: dict[str, Any], *keys: str, default: Any) -> Any:
    for key in keys:
        if key in tool_results:
            return tool_results[key]
    return default


def _resolve_public_file(raw_path: str, data_dir: Path) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise OnlineAdapterError(404, "file_not_found", f"file not found: {raw_path}") from exc

    allowed_roots = [data_dir.resolve(), Path.cwd().resolve()]
    if not any(_is_relative_to(resolved, root) for root in allowed_roots):
        raise OnlineAdapterError(403, "file_not_allowed", f"file is outside allowed roots: {raw_path}")
    if not resolved.is_file():
        raise OnlineAdapterError(404, "file_not_found", f"file not found: {raw_path}")
    return resolved


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _image_media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".bmp":
        return "image/bmp"
    if suffix in {".tif", ".tiff"}:
        return "image/tiff"
    if suffix == ".mp4" or suffix == ".m4v":
        return "video/mp4"
    if suffix == ".webm":
        return "video/webm"
    if suffix == ".mov":
        return "video/quicktime"
    if suffix == ".avi":
        return "video/x-msvideo"
    if suffix == ".mkv":
        return "video/x-matroska"
    return "application/octet-stream"


def _image_info_summary(image_infos: dict[str, Any]) -> dict[str, Any]:
    regions = sorted({str(info.get("region")) for info in image_infos.values() if info.get("region")})
    nodule_count = sum(1 for info in image_infos.values() if info.get("has_nodule") is True)
    return {
        "image_count": len(image_infos),
        "nodule_candidate_count": nodule_count,
        "regions": regions,
    }


def _plan_summary(plan: dict[str, Any]) -> dict[str, Any]:
    stages = plan.get("stages") or []
    tools: list[str] = []
    for stage in stages:
        for task in stage.get("tasks") or []:
            tool = task.get("tool")
            if tool:
                tools.append(str(tool))
    return {
        "stage_count": len(stages),
        "tool_count": len(tools),
        "tools": tools,
    }


def _tool_result_summary(tool_name: str, result: Any) -> dict[str, Any]:
    if isinstance(result, list):
        success_count = sum(1 for item in result if isinstance(item, dict) and item.get("success") is True)
        image_ids = [item.get("image_id") for item in result if isinstance(item, dict) and item.get("image_id")]
        return {
            "kind": "list",
            "count": len(result),
            "success_count": success_count,
            "image_ids": image_ids[:12],
        }
    if isinstance(result, dict):
        summary: dict[str, Any] = {
            "kind": "object",
            "success": result.get("success"),
            "keys": sorted(result.keys())[:12],
        }
        if "caption" in result:
            summary["caption"] = _truncate_text(result.get("caption"), 96)
        if "measurement_text" in result:
            summary["measurement_text"] = _truncate_text(result.get("measurement_text"), 96)
        if "fused_nodules" in result:
            summary["fused_nodule_count"] = len(result.get("fused_nodules") or [])
        if "total_nodule_instances" in result:
            summary["total_nodule_instances"] = result.get("total_nodule_instances")
        if tool_name == "image_infos":
            summary.update(_image_info_summary(result))
        return summary
    return {
        "kind": type(result).__name__,
        "value": _truncate_text(result, 96),
    }


def _truncate_text(value: Any, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _start_case_worker(
    runner: OnlineJobRunner,
    service: WorkflowService,
    job_id: str,
    prepared: dict[str, Any],
    overwrite: bool,
    auto_approve: bool,
) -> None:
    try:
        runner.update_job(job_id, status="preparing", stage="prepare", error=None)
        runner.append_event(job_id, stage="prepare", level="info", message="Inputs prepared")
        service.start_case(
            session_id=prepared["session_id"],
            case_id=prepared["case_id"],
            image_paths=prepared["image_paths"],
            overwrite=overwrite,
            report_template_profile=prepared.get("report_template_profile", DEFAULT_REPORT_TEMPLATE_PROFILE),
        )
        case_state = service.get_case(prepared["case_id"])
        image_infos = case_state.get("image_infos") or {}
        runner.append_event(
            job_id,
            stage="preprocess",
            level="info",
            message="Image preprocessing complete",
            payload={
                "summary": _image_info_summary(image_infos),
                "image_infos": image_infos,
            },
        )
        status = service.get_status(prepared["case_id"])
        runner.update_job(
            job_id,
            status=status["status"],
            stage="plan",
            pending_human_action=status.get("pending_human_action"),
            has_report=status.get("has_report", False),
            warnings_count=status.get("warnings_count", 0),
            tool_result_keys=status.get("tool_result_keys", []),
        )
        runner.append_event(
            job_id,
            stage="plan",
            level="info",
            message="Diagnostic plan ready",
            payload={
                "diagnostic_plan": case_state.get("diagnostic_plan") or {},
                "summary": _plan_summary(case_state.get("diagnostic_plan") or {}),
            },
        )
        if auto_approve:
            runner.update_job(job_id, status="running", stage="approve", error=None)
            runner.append_event(job_id, stage="approve", level="info", message="Auto approval accepted")
            _approve_worker(runner, service, job_id, prepared["case_id"], "online auto approve")
    except Exception as exc:
        _fail_job(runner, job_id, exc)


def _approve_worker(
    runner: OnlineJobRunner,
    service: WorkflowService,
    job_id: str,
    case_id: str,
    reason: str,
) -> None:
    try:
        case_before = service.get_case(case_id)
        runner.append_event(
            job_id,
            stage="execute",
            level="info",
            message="Executing planned diagnostic tools",
            payload={
                "diagnostic_plan": case_before.get("diagnostic_plan") or {},
                "summary": _plan_summary(case_before.get("diagnostic_plan") or {}),
            },
        )
        service.approve_plan(case_id, reason=reason)
        case_state = service.get_case(case_id)
        tool_results = case_state.get("tool_results") or {}
        for tool_name, tool_result in tool_results.items():
            runner.append_event(
                job_id,
                stage="tool",
                level="info",
                message=f"{tool_name} completed",
                payload={
                    "tool_name": tool_name,
                    "summary": _tool_result_summary(tool_name, tool_result),
                },
            )
        runner.append_event(
            job_id,
            stage="evidence",
            level="info",
            message="Evidence trace collected",
            payload={
                "tool_result_keys": sorted(tool_results.keys()),
                "evidence_trace": case_state.get("evidence_trace") or [],
            },
        )
        status = service.get_status(case_id)
        runner.update_job(
            job_id,
            status=status["status"],
            stage="report",
            pending_human_action=status.get("pending_human_action"),
            has_report=status.get("has_report", False),
            warnings_count=status.get("warnings_count", 0),
            tool_result_keys=status.get("tool_result_keys", []),
            error=None,
        )
        runner.append_event(
            job_id,
            stage="report",
            level="info",
            message="Report workflow finalized",
            payload={
                "report_chars": len(case_state.get("report_final") or ""),
                "warnings": case_state.get("warnings") or [],
                "tool_result_keys": status.get("tool_result_keys", []),
            },
        )
    except Exception as exc:
        _fail_job(runner, job_id, exc)


def _fail_job(runner: OnlineJobRunner, job_id: str, exc: Exception) -> None:
    runner.update_job(job_id, status="failed", stage="error", error=str(exc))
    runner.append_event(job_id, stage="error", level="error", message=str(exc))


def _contract_error(error: WorkflowError) -> HTTPException:
    return HTTPException(status_code=error.status_code, detail=error.as_dict())


def _adapter_error(error: OnlineAdapterError | OnlineJobError) -> HTTPException:
    return HTTPException(status_code=error.status_code, detail=error.as_dict())


app = create_online_app()
