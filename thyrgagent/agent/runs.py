"""Persistent asynchronous outer-agent runs and replayable events."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .graph import OuterAgentRuntime


TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}


class AgentRunStore:
    """Persist run snapshots and append-only sequenced events."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def create_run(self, *, session_id: str, request: dict[str, Any]) -> dict[str, Any]:
        run_id = f"run-{uuid4().hex[:16]}"
        now = _now()
        record = {
            "run_id": run_id,
            "session_id": session_id,
            "status": "queued",
            "request": dict(request),
            "result": None,
            "error": None,
            "last_sequence": 0,
            "created_at": now,
            "updated_at": now,
        }
        self._write_run(record)
        return record

    def get_run(self, run_id: str) -> dict[str, Any]:
        path = self._run_path(run_id)
        if not path.exists():
            raise FileNotFoundError(run_id)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"invalid agent run: {path}")
        return payload

    def list_runs(self, session_id: str | None = None) -> list[dict[str, Any]]:
        runs = [self.get_run(path.parent.name) for path in self.root.glob("run-*/run.json")]
        if session_id is not None:
            runs = [run for run in runs if run.get("session_id") == session_id]
        return sorted(runs, key=lambda item: str(item.get("created_at") or ""))

    def update_run(self, run_id: str, **updates: Any) -> dict[str, Any]:
        with self._lock:
            record = self.get_run(run_id)
            record.update(updates)
            record["updated_at"] = _now()
            self._write_run(record)
            return record

    def append_event(
        self,
        run_id: str,
        *,
        event_type: str,
        summary: str,
        payload: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record = self.get_run(run_id)
            sequence = int(record.get("last_sequence") or 0) + 1
            event = {
                "sequence": sequence,
                "run_id": run_id,
                "session_id": record.get("session_id"),
                "type": event_type,
                "summary": summary,
                "payload": payload or {},
                "timestamp": timestamp or _now(),
            }
            events_path = self._events_path(run_id)
            events_path.parent.mkdir(parents=True, exist_ok=True)
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            record["last_sequence"] = sequence
            record["updated_at"] = _now()
            self._write_run(record)
            return event

    def get_events(self, run_id: str, after_sequence: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            self.get_run(run_id)
            path = self._events_path(run_id)
            if not path.exists():
                return []
            events: list[dict[str, Any]] = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    if int(event.get("sequence") or 0) > after_sequence:
                        events.append(event)
            return events

    def _write_run(self, record: dict[str, Any]) -> None:
        path = self._run_path(record["run_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(path)

    def _run_path(self, run_id: str) -> Path:
        return self.root / _safe_run_id(run_id) / "run.json"

    def _events_path(self, run_id: str) -> Path:
        return self.root / _safe_run_id(run_id) / "events.jsonl"


class AgentRunManager:
    """Execute outer-agent runs in the background and publish observable events."""

    def __init__(self, *, runtime: OuterAgentRuntime, store: AgentRunStore):
        self.runtime = runtime
        self.store = store

    def start_run(
        self,
        *,
        session_id: str,
        message: str,
        selected_files: list[dict[str, Any]] | None = None,
        active_job_id: str | None = None,
        active_case_id: str | None = None,
    ) -> dict[str, Any]:
        request = {
            "message": message,
            "selected_files": list(selected_files or []),
            "active_job_id": active_job_id,
            "active_case_id": active_case_id,
        }
        run = self.store.create_run(session_id=session_id, request=request)
        self.store.append_event(
            run["run_id"],
            event_type="run_queued",
            summary="Agent run queued.",
            payload={},
        )
        thread = threading.Thread(target=self._execute, args=(run["run_id"],), daemon=True)
        thread.start()
        return run

    def _execute(self, run_id: str) -> None:
        run = self.store.update_run(run_id, status="running")
        self.store.append_event(
            run_id,
            event_type="run_started",
            summary="Agent run started.",
            payload={},
        )

        def event_sink(event: dict[str, Any]) -> None:
            self.store.append_event(
                run_id,
                event_type=str(event.get("type") or "agent_event"),
                summary=str(event.get("summary") or "Agent event"),
                payload=dict(event.get("payload") or {}),
                timestamp=event.get("timestamp"),
            )

        try:
            request = run["request"]
            result = self.runtime.invoke(
                session_id=run["session_id"],
                message=str(request.get("message") or ""),
                selected_files=list(request.get("selected_files") or []),
                active_job_id=request.get("active_job_id"),
                active_case_id=request.get("active_case_id"),
                event_sink=event_sink,
            )
            self.store.append_event(
                run_id,
                event_type="response_completed",
                summary="Agent response completed.",
                payload={"result": result},
            )
            self.store.update_run(run_id, status="completed", result=result, error=None)
        except Exception as exc:
            self.store.append_event(
                run_id,
                event_type="run_failed",
                summary="Agent run failed.",
                payload={"error_type": type(exc).__name__, "message": str(exc)},
            )
            self.store.update_run(
                run_id,
                status="failed",
                error={"type": type(exc).__name__, "message": str(exc)},
            )


def _safe_run_id(run_id: str) -> str:
    value = (run_id or "").strip()
    if not re.fullmatch(r"run-[A-Za-z0-9]{8,64}", value):
        raise ValueError("invalid run_id")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
