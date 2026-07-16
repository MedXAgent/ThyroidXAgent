"""FastAPI entrypoint for ThyRGAgent."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .config import Settings, load_settings
from .graph import ThyRGGraphRuntime
from .report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE, list_report_template_profiles
from .runtime import build_graph_runtime
from .workflow_service import WorkflowError, WorkflowService


class CreateCaseRequest(BaseModel):
    session_id: str = "api-session"
    case_id: str | None = None
    image_dir: str | None = None
    image_paths: list[str] = Field(default_factory=list)
    overwrite: bool = False
    report_template_profile: str = DEFAULT_REPORT_TEMPLATE_PROFILE


class HumanActionRequest(BaseModel):
    action: str
    node: str = "confirm_plan"
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    runtime = _runtime(settings)
    service = WorkflowService(runtime)
    app = FastAPI(title="ThyroidXAgent Reconstruction API")

    @app.get("/health")
    async def health():
        return {"status": "ok", "backend": runtime.backend_name}

    @app.get("/report-template-profiles")
    async def report_template_profiles():
        return {"default": DEFAULT_REPORT_TEMPLATE_PROFILE, "profiles": list_report_template_profiles()}

    @app.post("/cases")
    async def create_case(request: CreateCaseRequest):
        try:
            return service.start_case(
                session_id=request.session_id,
                case_id=request.case_id,
                image_dir=request.image_dir,
                image_paths=request.image_paths,
                overwrite=request.overwrite,
                report_template_profile=request.report_template_profile,
            )
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    @app.post("/case-inputs")
    async def upload_case_inputs(
        session_id: str = Form("api-session"),
        case_id: str | None = Form(None),
        note: str = Form(""),
        overwrite: bool = Form(False),
        files: list[UploadFile] = File(...),
    ):
        try:
            uploaded = []
            for file in files:
                uploaded.append((file.filename or "upload", await file.read()))
            return service.prepare_case_inputs(
                session_id=session_id,
                case_id=case_id,
                files=uploaded,
                note=note,
                overwrite=overwrite,
            )
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    @app.get("/cases/{case_id}")
    async def get_case(case_id: str):
        try:
            return service.get_case(case_id)
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    @app.get("/cases/{case_id}/status")
    async def get_status(case_id: str):
        try:
            return service.get_status(case_id)
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    @app.get("/cases/{case_id}/plan")
    async def get_plan(case_id: str):
        try:
            return service.get_plan(case_id)
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    @app.get("/cases/{case_id}/evidence")
    async def get_evidence(case_id: str):
        try:
            return service.get_evidence(case_id)
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    @app.post("/cases/{case_id}/resume")
    async def resume_case(case_id: str, request: HumanActionRequest):
        try:
            return service.resume_case(case_id, request.model_dump())
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    @app.get("/cases/{case_id}/report")
    async def get_report(case_id: str):
        try:
            return service.get_report(case_id)
        except WorkflowError as exc:
            raise _contract_error(exc) from exc

    return app


def _contract_error(error: WorkflowError) -> HTTPException:
    return HTTPException(status_code=error.status_code, detail=error.as_dict())


def _runtime(settings: Settings) -> ThyRGGraphRuntime:
    return build_graph_runtime(settings)


app = create_app()
