"""Assemble safe session, file, job, case, report, and evidence context."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from thyrgagent.online_jobs import OnlineJobError, OnlineJobRunner
from thyrgagent.session_files import SessionFileStore
from thyrgagent.workflow_service import WorkflowError, WorkflowService


class AgentContextAssembler:
    """Resolve only resources owned by the active Online session."""

    def __init__(
        self,
        *,
        service: WorkflowService,
        runner: OnlineJobRunner,
        file_store: SessionFileStore | None = None,
    ):
        self.service = service
        self.runner = runner
        self.file_store = file_store

    def build(
        self,
        *,
        session_id: str,
        selected_files: list[dict[str, Any]] | None = None,
        active_job_id: str | None = None,
        active_case_id: str | None = None,
    ) -> dict[str, Any]:
        files = self._resolve_files(session_id, selected_files or [])
        session_jobs = [job for job in self.runner.list_jobs() if job.get("session_id") == session_id]
        session_jobs.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
        active_job = self._resolve_active_job(
            session_id=session_id,
            session_jobs=session_jobs,
            active_job_id=active_job_id,
            active_case_id=active_case_id,
        )
        case_context = self._case_context(active_job) if active_job else self._direct_case_context(
            session_id,
            active_case_id,
        )
        return {
            "session_id": session_id,
            "selected_files": files,
            "selected_file_count": len(files),
            "selected_image_count": sum(1 for item in files if item.get("image_valid") is True),
            "selected_video_count": sum(1 for item in files if item.get("video_valid") is True),
            "job_count": len(session_jobs),
            "active_job": _job_summary(active_job) if active_job else None,
            "active_case": case_context,
            "capabilities": [
                "conversation",
                "file_context",
                "image_metadata_perception",
                "focused_nodule_analysis",
                "video_keyframe_extraction",
                "case_status",
                "report_summary",
                "evidence_inspection",
                "thyroid-report-generation",
            ],
        }

    def _resolve_files(
        self,
        session_id: str,
        selected_files: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if self.file_store is None:
            return [_normalize_file(item) for item in selected_files]
        file_ids = [str(item.get("file_id")) for item in selected_files if item.get("file_id")]
        if file_ids:
            resolved = self.file_store.resolve_files(session_id, file_ids)
            if resolved:
                return [_normalize_file(item) for item in resolved]
        if selected_files:
            return [_normalize_file(item) for item in selected_files]
        return [_normalize_file(item) for item in self.file_store.list_files(session_id)]

    def _resolve_active_job(
        self,
        *,
        session_id: str,
        session_jobs: list[dict[str, Any]],
        active_job_id: str | None,
        active_case_id: str | None,
    ) -> dict[str, Any] | None:
        if active_job_id:
            try:
                job = self.runner.get_job(active_job_id)
            except OnlineJobError:
                return None
            return job if job.get("session_id") == session_id else None
        if active_case_id:
            return next((job for job in session_jobs if job.get("case_id") == active_case_id), None)
        return session_jobs[0] if session_jobs else None

    def _case_context(self, job: dict[str, Any]) -> dict[str, Any] | None:
        case_id = str(job.get("case_id") or "")
        if not case_id:
            return None
        try:
            state = self.service.get_case(case_id)
        except WorkflowError:
            return None
        return self._case_context_from_state(state, job)

    def _direct_case_context(self, session_id: str, case_id: str | None) -> dict[str, Any] | None:
        if not case_id:
            return None
        try:
            state = self.service.get_case(case_id)
        except WorkflowError:
            return None
        if state.get("session_id") != session_id:
            return None
        return self._case_context_from_state(state, {"case_id": case_id, "image_paths": state.get("input_images") or []})

    @staticmethod
    def _case_context_from_state(state: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        case_id = str(job.get("case_id") or state.get("case_id") or "")
        image_infos = state.get("image_infos") or {}
        report = str(state.get("report_final") or "")
        plan = state.get("diagnostic_plan") or {}
        return {
            "case_id": case_id,
            "status": state.get("status"),
            "input_count": len(state.get("input_images") or job.get("image_paths") or []),
            "uploaded_file_names": [Path(path).name for path in (job.get("image_paths") or [])],
            "image_info_count": len(image_infos),
            "regions": sorted({str(info.get("region")) for info in image_infos.values() if info.get("region")}),
            "nodule_candidate_count": sum(1 for info in image_infos.values() if info.get("has_nodule") is True),
            "plan": plan,
            "report": report,
            "report_available": bool(report),
            "warnings": list(state.get("warnings") or []),
            "evidence_trace": list(state.get("evidence_trace") or []),
            "tool_result_keys": sorted((state.get("tool_results") or {}).keys()),
            "pending_human_action": state.get("pending_human_action"),
        }


def _normalize_file(item: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "file_id": item.get("file_id"),
        "name": Path(str(item.get("name") or "unnamed")).name,
        "original_name": item.get("original_name"),
        "size": max(0, int(item.get("size") or 0)),
        "content_type": str(item.get("content_type") or item.get("type") or "application/octet-stream"),
        "sha256": item.get("sha256"),
        "stored_path": item.get("stored_path"),
        "image_valid": item.get("image_valid"),
        "video_valid": item.get("video_valid"),
        "media_type": item.get("media_type"),
        "width": item.get("width"),
        "height": item.get("height"),
        "mode": item.get("mode"),
        "format": item.get("format"),
        "aspect_ratio": item.get("aspect_ratio"),
        "fps": item.get("fps"),
        "frame_count": item.get("frame_count"),
        "duration_seconds": item.get("duration_seconds"),
        "warnings": list(item.get("warnings") or []),
    }
    return {key: value for key, value in normalized.items() if value is not None}


def _job_summary(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job.get("job_id"),
        "case_id": job.get("case_id"),
        "status": job.get("status"),
        "stage": job.get("stage"),
        "pending_human_action": job.get("pending_human_action"),
        "has_report": bool(job.get("has_report")),
        "input_count": len(job.get("image_paths") or []),
    }
