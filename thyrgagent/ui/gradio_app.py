"""Gradio debug app and pure UI service helpers for ThyRGAgent."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from thyrgagent.config import Settings
from thyrgagent.graph import ThyRGGraphRuntime
from thyrgagent.runtime import build_graph_runtime


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_supported_images(image_dir: str) -> list[str]:
    path = Path(image_dir).expanduser()
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"image dir not found: {path}")
    return [
        str(item)
        for item in sorted(path.iterdir())
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    ]


def format_plan_summary(plan: dict[str, Any]) -> str:
    lines: list[str] = []
    for index, stage in enumerate(plan.get("stages") or [], start=1):
        stage_name = stage.get("stage_name") or f"stage {index}"
        tools = [str(task.get("tool") or "unknown") for task in stage.get("tasks") or []]
        lines.append(f"{index}. {stage_name}: {', '.join(tools)}")
    return "\n".join(lines)


def _read_tool_call_names(case_dir: Path) -> list[str]:
    path = case_dir / "tool_calls.jsonl"
    if not path.exists():
        return []
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("name"):
            names.append(str(payload["name"]))
    return names


class ThyRGDebugAppService:
    def __init__(self, settings: Settings, runtime: ThyRGGraphRuntime | None = None):
        self.settings = settings
        self.runtime = runtime or build_graph_runtime(settings)

    def copy_uploads(self, file_paths: list[str], session_id: str, case_id: str) -> list[str]:
        target_dir = self.settings.data_dir / "uploads" / session_id / case_id
        target_dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for index, raw_path in enumerate(file_paths):
            source = Path(raw_path)
            if not source.exists() or not source.is_file() or source.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            target = target_dir / f"{index:03d}_{source.name}"
            shutil.copy2(source, target)
            copied.append(str(target))
        return copied

    def start_case(
        self,
        image_dir: str = "",
        uploaded_files: list[str] | None = None,
        case_id: str = "",
        session_id: str = "gradio-session",
    ) -> dict[str, Any]:
        case_id = case_id.strip() or f"case-{uuid4().hex[:12]}"
        uploaded_files = uploaded_files or []
        if uploaded_files:
            image_paths = self.copy_uploads(uploaded_files, session_id, case_id)
        else:
            image_paths = list_supported_images(image_dir)
        if not image_paths:
            raise ValueError("No supported thyroid ultrasound images were provided.")
        state = self.runtime.start_case(session_id=session_id, case_id=case_id, image_paths=image_paths)
        return self.summarize_state(state)

    def approve_case(self, case_id: str) -> dict[str, Any]:
        state = self.runtime.resume_case(
            case_id,
            human_action={"action": "approve", "node": "confirm_plan", "reason": "gradio debug approval"},
        )
        return self.summarize_state(state)

    def summarize_state(self, state: dict[str, Any]) -> dict[str, Any]:
        case_id = str(state.get("case_id") or "")
        case_dir = self.runtime.memory.case_dir(case_id)
        return {
            "case_id": case_id,
            "status": state.get("status"),
            "plan_summary": format_plan_summary(state.get("diagnostic_plan") or {}),
            "report_final": state.get("report_final") or "",
            "warnings": state.get("warnings") or [],
            "evidence_trace": state.get("evidence_trace") or [],
            "artifact_dir": str(case_dir),
            "tool_call_names": _read_tool_call_names(case_dir),
        }


def require_gradio():
    try:
        import gradio as gr
    except Exception as exc:
        raise RuntimeError("Gradio is not installed. Install it with: python -m pip install gradio") from exc
    return gr


def create_debug_demo(service: ThyRGDebugAppService):
    gr = require_gradio()

    def start_case(image_dir, files, case_id, session_id):
        uploaded = [getattr(item, "name", str(item)) for item in (files or [])]
        result = service.start_case(
            image_dir=image_dir or "",
            uploaded_files=uploaded,
            case_id=case_id or "",
            session_id=session_id or "gradio-session",
        )
        return (
            result["case_id"],
            result["status"],
            result["plan_summary"],
            "",
            json.dumps(result["evidence_trace"], ensure_ascii=False, indent=2),
            "\n".join(result["tool_call_names"]),
            result["artifact_dir"],
        )

    def approve_case(case_id):
        result = service.approve_case(case_id)
        return (
            result["status"],
            result["report_final"],
            json.dumps(result["evidence_trace"], ensure_ascii=False, indent=2),
            "\n".join(result["tool_call_names"]),
            result["artifact_dir"],
        )

    with gr.Blocks(title="ThyroidXAgent Debug App") as demo:
        gr.Markdown("# ThyroidXAgent Debug App")
        with gr.Row():
            with gr.Column(scale=1):
                image_dir = gr.Textbox(label="Image directory")
                files = gr.File(label="Upload images", file_count="multiple")
                case_id = gr.Textbox(label="Case ID (optional)")
                session_id = gr.Textbox(label="Session ID", value="gradio-session")
                start_button = gr.Button("Start case")
                approve_button = gr.Button("Approve plan and generate report")
            with gr.Column(scale=2):
                active_case_id = gr.Textbox(label="Active case ID")
                status = gr.Textbox(label="Status")
                plan = gr.Textbox(label="Plan", lines=8)
                report = gr.Textbox(label="Report", lines=12)
                evidence = gr.Textbox(label="Evidence trace", lines=10)
                tool_calls = gr.Textbox(label="Tool calls", lines=4)
                artifact_dir = gr.Textbox(label="Artifact directory")

        start_button.click(
            start_case,
            inputs=[image_dir, files, case_id, session_id],
            outputs=[active_case_id, status, plan, report, evidence, tool_calls, artifact_dir],
        )
        approve_button.click(
            approve_case,
            inputs=[active_case_id],
            outputs=[status, report, evidence, tool_calls, artifact_dir],
        )
    return demo
