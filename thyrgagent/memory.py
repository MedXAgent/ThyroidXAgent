"""Local JSON memory for sessions and case state."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .state import ThyRGAgentState


class JsonMemoryStore:
    """Persist session and case state to a local directory."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.cases_dir = self.data_dir / "cases"
        self.sessions_dir = self.data_dir / "sessions"
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def case_dir(self, case_id: str) -> Path:
        if not case_id:
            raise ValueError("case_id is required")
        return self.cases_dir / case_id

    def case_exists(self, case_id: str) -> bool:
        if not case_id:
            return False
        return (self.case_dir(case_id) / "state.json").exists() or (self.cases_dir / f"{case_id}.json").exists()

    def save_case(self, state: ThyRGAgentState) -> None:
        case_id = state.get("case_id")
        if not case_id:
            raise ValueError("state.case_id is required")
        payload = dict(state)
        case_dir = self.case_dir(case_id)
        self._write_json(case_dir / "state.json", payload)
        self._write_json(
            case_dir / "inputs" / "manifest.json",
            {"case_id": case_id, "input_images": list(state.get("input_images") or [])},
        )
        self._write_text(case_dir / "report.txt", str(state.get("report_final") or ""))
        self._write_jsonl(case_dir / "evidence_trace.jsonl", list(state.get("evidence_trace") or []))

    def load_case(self, case_id: str) -> ThyRGAgentState:
        state_path = self.case_dir(case_id) / "state.json"
        if state_path.exists():
            data = self._read_json(state_path)
            return data  # type: ignore[return-value]
        data = self._read_json(self.cases_dir / f"{case_id}.json")
        return data  # type: ignore[return-value]

    def append_case_event(self, case_id: str, filename: str, event: dict[str, Any]) -> None:
        if not filename.endswith(".jsonl"):
            raise ValueError("case event filename must end with .jsonl")
        path = self.case_dir(case_id) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_json_safe(event), ensure_ascii=False) + "\n")

    def reset_case_events(self, case_id: str, filename: str) -> None:
        if not filename.endswith(".jsonl"):
            raise ValueError("case event filename must end with .jsonl")
        path = self.case_dir(case_id) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    def save_session(self, session_id: str, session_state: dict[str, Any]) -> None:
        if not session_id:
            raise ValueError("session_id is required")
        self._write_json(self.sessions_dir / f"{session_id}.json", session_state)

    def load_session(self, session_id: str) -> dict[str, Any]:
        return self._read_json(self.sessions_dir / f"{session_id}.json")

    @staticmethod
    def _write_json(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(_json_safe(data), f, ensure_ascii=False, indent=2)
        temp_path.replace(path)

    @staticmethod
    def _write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(text, encoding="utf-8")
        temp_path.replace(path)

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(_json_safe(row), ensure_ascii=False) + "\n")
        temp_path.replace(path)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(str(path))
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"expected JSON object in {path}")
        return data


def _json_safe(value: Any) -> Any:
    """Convert model/tool outputs into JSON-native values."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value
