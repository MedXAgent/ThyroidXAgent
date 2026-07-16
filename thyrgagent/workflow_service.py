"""Shared public workflow contract for ThyRG report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from .graph import ThyRGGraphRuntime
from .report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE, ReportProfileError, normalize_report_template_profile


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class WorkflowError(Exception):
    """Business error for public workflow callers."""

    def __init__(self, status_code: int, code: str, message: str, case_id: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.case_id = case_id

    def as_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "case_id": self.case_id}}


class WorkflowService:
    """High-level report workflow operations shared by API, MCP, and future adapters."""

    def __init__(self, runtime: ThyRGGraphRuntime):
        self.runtime = runtime

    def start_case(
        self,
        session_id: str = "workflow-session",
        case_id: str | None = None,
        image_dir: str | None = None,
        image_paths: list[str] | None = None,
        overwrite: bool = False,
        report_template_profile: str = DEFAULT_REPORT_TEMPLATE_PROFILE,
    ) -> dict[str, Any]:
        case_id = case_id or f"case-{uuid4().hex[:12]}"
        try:
            profile = normalize_report_template_profile(report_template_profile)
        except ReportProfileError as exc:
            raise WorkflowError(400, "unsupported_report_template_profile", str(exc), case_id=case_id) from exc
        resolved = self._resolve_case_images(case_id, image_dir=image_dir, image_paths=image_paths or [])
        if self.runtime.memory.case_exists(case_id) and not overwrite:
            raise WorkflowError(409, "case_already_exists", f"case already exists: {case_id}", case_id=case_id)
        return self.runtime.start_case(
            session_id=session_id,
            case_id=case_id,
            image_paths=resolved,
            report_template_profile=profile,
        )

    def get_case(self, case_id: str) -> dict[str, Any]:
        return self._load_case(case_id)

    def get_plan(self, case_id: str) -> dict[str, Any]:
        state = self._load_case(case_id)
        return {
            "case_id": case_id,
            "status": state.get("status"),
            "diagnostic_plan": state.get("diagnostic_plan", {}),
            "pending_human_action": state.get("pending_human_action"),
        }

    def get_status(self, case_id: str) -> dict[str, Any]:
        state = self._load_case(case_id)
        pending = state.get("pending_human_action")
        return {
            "case_id": case_id,
            "status": state.get("status"),
            "pending_human_action": pending.get("node") if isinstance(pending, dict) else pending,
            "has_report": bool(state.get("report_final")),
            "warnings_count": len(state.get("warnings") or []),
            "tool_result_keys": sorted((state.get("tool_results") or {}).keys()),
        }

    def approve_plan(self, case_id: str, reason: str = "") -> dict[str, Any]:
        return self.resume_case(
            case_id,
            {"action": "approve", "node": "confirm_plan", "reason": reason},
        )

    def resume_case(self, case_id: str, human_action: dict[str, Any]) -> dict[str, Any]:
        state = self._load_case(case_id)
        if not state.get("pending_human_action"):
            raise WorkflowError(
                409,
                "no_pending_human_action",
                "Case has no pending human action to resume",
                case_id=case_id,
            )
        return self.runtime.resume_case(case_id, dict(human_action))

    def get_report(self, case_id: str) -> dict[str, Any]:
        state = self._load_case(case_id)
        return {
            "case_id": case_id,
            "report_final": state.get("report_final", ""),
            "warnings": state.get("warnings", []),
            "evidence_trace": state.get("evidence_trace", []),
            "report_template_profile": state.get("report_template_profile", DEFAULT_REPORT_TEMPLATE_PROFILE),
        }

    def get_evidence(self, case_id: str) -> dict[str, Any]:
        state = self._load_case(case_id)
        return {
            "case_id": case_id,
            "status": state.get("status"),
            "warnings": state.get("warnings", []),
            "evidence_trace": state.get("evidence_trace", []),
            "tool_result_keys": sorted((state.get("tool_results") or {}).keys()),
        }

    def prepare_case_inputs(
        self,
        *,
        session_id: str = "api-session",
        case_id: str | None = None,
        files: list[tuple[str, bytes]],
        note: str = "",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        case_id = case_id or f"case-{uuid4().hex[:12]}"
        if not files:
            raise WorkflowError(400, "missing_upload_files", "Provide at least one image file", case_id=case_id)

        upload_dir = self.runtime.memory.data_dir / "uploads" / case_id
        if upload_dir.exists() and any(upload_dir.iterdir()) and not overwrite:
            raise WorkflowError(409, "case_input_already_exists", f"case input already exists: {case_id}", case_id=case_id)
        upload_dir.mkdir(parents=True, exist_ok=True)

        image_paths: list[str] = []
        for index, (filename, content) in enumerate(files, start=1):
            suffix = Path(filename).suffix.lower()
            if suffix not in IMAGE_EXTENSIONS:
                raise WorkflowError(
                    400,
                    "unsupported_upload_file",
                    f"unsupported upload file extension: {filename}",
                    case_id=case_id,
                )
            safe_name = _safe_upload_name(filename)
            target = upload_dir / f"{index:03d}-{safe_name}"
            target.write_bytes(content)
            image_paths.append(str(target))

        return {
            "session_id": session_id,
            "case_id": case_id,
            "image_paths": image_paths,
            "note": note,
        }

    def _load_case(self, case_id: str) -> dict[str, Any]:
        try:
            return self.runtime.memory.load_case(case_id)
        except FileNotFoundError as exc:
            raise WorkflowError(404, "case_not_found", f"case not found: {case_id}", case_id=case_id) from exc

    def _resolve_case_images(
        self,
        case_id: str,
        image_dir: str | None = None,
        image_paths: list[str] | None = None,
    ) -> list[str]:
        image_paths = image_paths or []
        has_image_dir = bool(image_dir)
        has_image_paths = bool(image_paths)
        if has_image_dir == has_image_paths:
            raise WorkflowError(
                400,
                "missing_case_images",
                "Provide exactly one of image_dir or image_paths",
                case_id=case_id,
            )
        if has_image_paths:
            return list(image_paths)

        path = Path(str(image_dir)).expanduser()
        if not path.exists() or not path.is_dir():
            raise WorkflowError(400, "image_dir_not_found", f"image dir not found: {path}", case_id=case_id)
        resolved = [
            str(item)
            for item in sorted(path.iterdir())
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not resolved:
            raise WorkflowError(400, "no_image_files", f"no image files found in: {path}", case_id=case_id)
        return resolved


def _safe_upload_name(filename: str) -> str:
    name = Path(filename).name.strip()
    safe = "".join(char if char.isalnum() or char in {".", "_", "-"} else "_" for char in name)
    return safe or f"upload{uuid4().hex[:8]}"
