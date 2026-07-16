"""Persistent, session-isolated conversation memory."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ConversationStore:
    """Store append-only user/assistant exchanges as atomic JSON documents."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def load(self, session_id: str) -> dict[str, Any]:
        path = self._path(session_id)
        if not path.exists():
            return {"session_id": session_id, "messages": [], "updated_at": None}
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            raise ValueError(f"invalid conversation document: {path}")
        return payload

    def append_exchange(
        self,
        session_id: str,
        *,
        user_message: str,
        assistant_message: str,
        action: dict[str, Any],
        context_summary: dict[str, Any],
        events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conversation = self.load(session_id)
            conversation["messages"].extend(
                [
                    {"role": "user", "content": user_message, "timestamp": now},
                    {
                        "role": "assistant",
                        "content": assistant_message,
                        "timestamp": now,
                        "action": dict(action),
                        "context_summary": dict(context_summary),
                        "events": list(events),
                    },
                ]
            )
            conversation["updated_at"] = now
            self._write(self._path(session_id), conversation)
            return conversation

    def _path(self, session_id: str) -> Path:
        value = (session_id or "").strip()
        if not value or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value):
            raise ValueError("session_id contains unsupported characters")
        return self.root / f"{value}.json"

    @staticmethod
    def _write(path: Path, payload: dict[str, Any]) -> None:
        temp_path = path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(path)
