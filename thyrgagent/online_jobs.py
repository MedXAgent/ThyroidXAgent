"""Persistent Online workbench job records and events."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4


class OnlineJobError(Exception):
    """Business error for Online workbench job operations."""

    def __init__(self, status_code: int, code: str, message: str, case_id: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.case_id = case_id

    def as_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "case_id": self.case_id}}


class OnlineJobRunner:
    """Persist Online job metadata and append-only event logs."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def create_job(
        self,
        *,
        session_id: str,
        case_id: str,
        workflow_mode: str,
        prompt: str,
        image_paths: list[str],
        report_template_profile: str = "default",
    ) -> dict[str, Any]:
        now = _now()
        record = {
            "job_id": f"job-{uuid4().hex[:12]}",
            "case_id": case_id,
            "session_id": session_id,
            "workflow_mode": workflow_mode,
            "prompt": prompt,
            "status": "queued",
            "stage": "queued",
            "pending_human_action": None,
            "has_report": False,
            "created_at": now,
            "updated_at": now,
            "input_count": len(image_paths),
            "image_paths": list(image_paths),
            "report_template_profile": report_template_profile,
            "error": None,
        }
        self._write_job(record)
        self.append_event(record["job_id"], stage="queued", level="info", message="Job queued")
        return record

    def get_job(self, job_id: str) -> dict[str, Any]:
        path = self._job_path(job_id)
        if not path.exists():
            raise OnlineJobError(404, "online_job_not_found", f"online job not found: {job_id}")
        return _read_json(path)

    def list_jobs(self) -> list[dict[str, Any]]:
        return [_read_json(path) for path in sorted(self.root.glob("job-*.json"))]

    def update_job(self, job_id: str, **updates: Any) -> dict[str, Any]:
        with self._lock:
            record = self.get_job(job_id)
            record.update(updates)
            record["updated_at"] = _now()
            self._write_job(record)
            return record

    def append_event(
        self,
        job_id: str,
        *,
        stage: str,
        level: str,
        message: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record = self.get_job(job_id) if self._job_path(job_id).exists() else {"job_id": job_id, "case_id": None}
        event = {
            "timestamp": _now(),
            "job_id": job_id,
            "case_id": record.get("case_id"),
            "stage": stage,
            "level": level,
            "message": message,
            "payload": payload or {},
        }
        path = self._events_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def get_events(self, job_id: str) -> list[dict[str, Any]]:
        self.get_job(job_id)
        path = self._events_path(job_id)
        if not path.exists():
            return []
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def run_background(self, target: Callable[[], None]) -> threading.Thread:
        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        return thread

    def _write_job(self, record: dict[str, Any]) -> None:
        path = self._job_path(record["job_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(path)

    def _job_path(self, job_id: str) -> Path:
        return self.root / f"{_safe_id(job_id)}.json"

    def _events_path(self, job_id: str) -> Path:
        return self.root / f"{_safe_id(job_id)}.events.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in value)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data
