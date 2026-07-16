"""MedRAX-style tool wrapper around the constrained ThyRG report workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Type
from uuid import uuid4

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from thyrgagent.graph import ThyRGGraphRuntime
from thyrgagent.report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class ThyRGReportWorkflowInput(BaseModel):
    """Input schema for the ThyRG report workflow tool."""

    action: Literal["start", "resume"] = Field(..., description="Start a new case or resume a pending case")
    image_dir: str | None = Field(None, description="Directory containing thyroid ultrasound images")
    case_id: str | None = Field(None, description="Case identifier. Required for resume; optional for start")
    session_id: str = Field("chat-session", description="Conversation/session identifier")
    approve: bool = Field(True, description="Whether to approve the pending human action during resume")
    report_template_profile: Literal["default", "KMVE"] = Field(
        DEFAULT_REPORT_TEMPLATE_PROFILE,
        description="Case-scoped phase-to-report template profile",
    )


class ThyRGReportWorkflowTool(BaseTool):
    """Tool that runs the constrained ThyRG diagnostic report workflow."""

    name: str = "thyrg_report_workflow"
    description: str = (
        "Creates or resumes a thyroid ultrasound report generation case. "
        "Use action='start' with image_dir to create a case and action='resume' with case_id to continue "
        "after human approval. Reports are generated from structured workflow facts."
    )
    args_schema: Type[BaseModel] = ThyRGReportWorkflowInput
    _runtime: ThyRGGraphRuntime = PrivateAttr()

    def __init__(self, runtime: ThyRGGraphRuntime, **kwargs: Any):
        super().__init__(**kwargs)
        self._runtime = runtime

    def start_case(
        self,
        image_dir: str,
        session_id: str = "chat-session",
        case_id: str | None = None,
        report_template_profile: str = DEFAULT_REPORT_TEMPLATE_PROFILE,
    ) -> dict[str, Any]:
        image_paths = _list_images(Path(image_dir).expanduser())
        state = self._runtime.start_case(
            session_id=session_id,
            case_id=case_id or f"case-{uuid4().hex[:12]}",
            image_paths=image_paths,
            report_template_profile=report_template_profile,
        )
        return _summarize_state(state)

    def resume_case(self, case_id: str, approve: bool = True) -> dict[str, Any]:
        state = self._runtime.resume_case(
            case_id,
            human_action={
                "action": "approve" if approve else "reject",
                "node": "confirm_plan",
                "reason": "report workflow tool resume",
            },
        )
        return _summarize_state(state)

    def _run(
        self,
        action: Literal["start", "resume"],
        image_dir: str | None = None,
        case_id: str | None = None,
        session_id: str = "chat-session",
        approve: bool = True,
        report_template_profile: Literal["default", "KMVE"] = DEFAULT_REPORT_TEMPLATE_PROFILE,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        if action == "start":
            if not image_dir:
                return {"error": "image_dir is required for action=start"}
            return self.start_case(
                image_dir=image_dir,
                session_id=session_id,
                case_id=case_id,
                report_template_profile=report_template_profile,
            )
        if not case_id:
            return {"error": "case_id is required for action=resume"}
        return self.resume_case(case_id=case_id, approve=approve)


def _list_images(image_dir: Path) -> list[str]:
    if not image_dir.exists() or not image_dir.is_dir():
        raise FileNotFoundError(f"image dir not found: {image_dir}")
    image_paths = [
        str(path)
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        raise ValueError(f"no image files found in: {image_dir}")
    return image_paths


def _summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    plan = state.get("diagnostic_plan") or {}
    task_names: list[str] = []
    for stage in plan.get("stages") or []:
        task_names.extend(task.get("tool", "unknown") for task in stage.get("tasks") or [])
    return {
        "case_id": state.get("case_id"),
        "status": state.get("status"),
        "pending_human_action": state.get("pending_human_action"),
        "plan_summary": ", ".join(task_names),
        "report_final": state.get("report_final", ""),
        "warnings": state.get("warnings", []),
        "evidence_trace": state.get("evidence_trace", []),
        "report_template_profile": state.get("report_template_profile", DEFAULT_REPORT_TEMPLATE_PROFILE),
    }
