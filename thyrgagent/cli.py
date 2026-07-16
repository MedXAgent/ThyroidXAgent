"""Command line entrypoints for the reconstructed ThyRGAgent."""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from pathlib import Path
from uuid import uuid4

from .agent.agent import ThyRGConversationalAgent
from .agent.context import AgentContextAssembler
from .agent.graph import OuterAgentRuntime
from .agent.memory import ConversationStore
from .config import Settings, load_settings
from .graph import ThyRGGraphRuntime
from .llm import LLMClient, _extract_image_dir
from .nodule_analysis import NoduleAnalysisService
from .online_jobs import OnlineJobRunner
from .perception import ImagePerceptionService
from .replay_fixture import export_replay_fixture
from .report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE, PROFILE_DEFINITIONS
from .runtime import build_conversational_agent, build_graph_runtime
from .session_files import SessionFileStore
from .workflow_service import WorkflowService
from .video_inputs import VideoInputService
from .video_keyframes import VIDEO_SUFFIXES


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TOOL_BACKENDS = ["mock", "replay", "local", "http"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Conversational ThyroidXAgent")
    parser.add_argument("--data-dir", type=str, default=None, help="state directory")
    parser.add_argument("--tool-backend", choices=TOOL_BACKENDS, default=None)
    parser.add_argument("--replay-dir", type=str, default=None)
    parser.add_argument("--http-tool-base-url", type=str, default=None)

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_case = subparsers.add_parser("run-case", help="run one case from an image directory")
    run_case.add_argument("--image-dir", required=True)
    run_case.add_argument("--case-id", default=None)
    run_case.add_argument("--session-id", default="cli-session")
    run_case.add_argument("--auto-approve", action="store_true")
    run_case.add_argument(
        "--report-template-profile",
        choices=sorted(PROFILE_DEFINITIONS),
        default=DEFAULT_REPORT_TEMPLATE_PROFILE,
    )

    resume = subparsers.add_parser("resume", help="resume a paused case")
    resume.add_argument("--case-id", required=True)
    resume.add_argument("--approve", action="store_true")

    export_replay = subparsers.add_parser("export-replay", help="export a replay fixture from a completed case")
    export_replay.add_argument("--case-dir", required=True)
    export_replay.add_argument("--output-dir", required=True)
    export_replay.add_argument("--no-overwrite", action="store_true")

    subparsers.add_parser("chat", help="start a simple task-oriented chat loop")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = _settings_from_args(args)
    runtime = _runtime(settings)

    if args.command == "run-case":
        return _run_case(args, runtime)
    if args.command == "resume":
        return _resume(args, runtime)
    if args.command == "export-replay":
        return _export_replay(args)
    if args.command == "chat":
        return _chat(settings, runtime)
    parser.error(f"unknown command: {args.command}")
    return 2


def _settings_from_args(args) -> Settings:
    base = load_settings()
    return Settings(
        llm_provider=base.llm_provider,
        llm_base_url=base.llm_base_url,
        llm_model=base.llm_model,
        llm_api_key=base.llm_api_key,
        data_dir=args.data_dir or base.data_dir,
        model_root=base.model_root,
        artifact_dir=base.artifact_dir,
        log_dir=base.log_dir,
        device=base.device,
        tool_backend=args.tool_backend or base.tool_backend,
        replay_dir=args.replay_dir or base.replay_dir,
        tage_config_json=base.tage_config_json,
        http_tool_base_url=args.http_tool_base_url or base.http_tool_base_url,
    )


def _runtime(settings: Settings) -> ThyRGGraphRuntime:
    return build_graph_runtime(settings)


def _run_case(args, runtime: ThyRGGraphRuntime) -> int:
    image_dir = Path(args.image_dir)
    if not image_dir.exists() or not image_dir.is_dir():
        print(f"image dir not found: {image_dir}", file=sys.stderr)
        return 2
    image_paths = _list_images(image_dir)
    if not image_paths:
        print(f"no image files found in: {image_dir}", file=sys.stderr)
        return 2

    state = runtime.start_case(
        session_id=args.session_id,
        case_id=args.case_id or f"case-{uuid4().hex[:12]}",
        image_paths=image_paths,
        report_template_profile=args.report_template_profile,
    )
    print(f"case_id: {state['case_id']}")
    print(f"status: {state['status']}")

    if args.auto_approve:
        state = runtime.resume_case(
            state["case_id"],
            human_action={"action": "approve", "node": "confirm_plan", "reason": "auto-approve"},
        )
        print(state["report_final"])
    else:
        print("pending_human_action:", state.get("pending_human_action"))
    return 0


def _resume(args, runtime: ThyRGGraphRuntime) -> int:
    action = "approve" if args.approve else "continue"
    state = runtime.resume_case(args.case_id, {"action": action, "node": "confirm_plan"})
    print(f"status: {state['status']}")
    if state.get("report_final"):
        print(state["report_final"])
    return 0


def _export_replay(args) -> int:
    manifest = export_replay_fixture(
        case_dir=args.case_dir,
        output_dir=args.output_dir,
        overwrite=not args.no_overwrite,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _chat(
    settings: Settings,
    runtime: ThyRGGraphRuntime,
    llm: LLMClient | None = None,
    agent: ThyRGConversationalAgent | None = None,
) -> int:
    if agent is not None:
        return _legacy_chat_loop(agent)
    file_store = SessionFileStore(settings.data_dir / "session_files")
    service = WorkflowService(runtime)
    perception = ImagePerceptionService(
        tools=runtime.tools,
        root=settings.data_dir / "perception",
    )
    outer_agent = OuterAgentRuntime(
        llm=llm or LLMClient(settings),
        memory=ConversationStore(settings.data_dir / "conversations"),
        context=AgentContextAssembler(
            service=service,
            runner=OnlineJobRunner(settings.data_dir / "online_jobs"),
            file_store=file_store,
        ),
        perception=perception,
        nodule_analysis=NoduleAnalysisService(
            tools=runtime.tools,
            perception=perception,
            root=settings.data_dir / "nodule_analysis",
        ),
        video_inputs=VideoInputService(
            tools=runtime.tools,
            file_store=file_store,
            root=settings.data_dir / "video_inputs",
            sample_step=settings.video_sample_step,
            confidence_threshold=settings.video_confidence_threshold,
            max_frames_per_group=settings.video_max_frames_per_group,
        ),
    )
    session_id = "cli-session"
    pending_case_id: str | None = None
    print("ThyroidXAgent chat. Type 'exit' to quit.")
    while True:
        try:
            message = input("> ")
        except EOFError:
            return 0
        stripped = message.strip()
        if stripped.lower() in {"exit", "quit"}:
            return 0
        if pending_case_id and stripped.lower() in {"继续", "确认", "开始", "approve", "yes", "y", "ok"}:
            state = service.approve_plan(pending_case_id, reason="approved in CLI chat")
            print(state.get("report_final") or f"病例状态：{state.get('status')}")
            pending_case_id = None
            continue

        media_source = _extract_image_dir(message)
        selected_files: list[dict] = []
        if media_source:
            path = Path(media_source).expanduser()
            media_paths = _list_media(path) if path.is_dir() else [str(path)] if _is_media_file(path) else []
            if media_paths:
                staged = file_store.stage_files(
                    session_id,
                    [
                        (
                            item.name,
                            item.read_bytes(),
                            mimetypes.guess_type(item.name)[0] or "application/octet-stream",
                        )
                        for item in map(Path, media_paths)
                    ],
                )
                selected_files = staged

        result = outer_agent.invoke(
            session_id=session_id,
            message=message,
            selected_files=selected_files,
            active_case_id=pending_case_id,
        )
        if result["action"].get("proposed_workflow") == "thyroid-report-generation":
            video_event = next(
                (
                    event
                    for event in reversed(result.get("events") or [])
                    if event.get("type") == "video_processing_completed"
                ),
                None,
            )
            report_inputs = (
                (video_event.get("payload") or {}).get("report_input_files")
                if video_event
                else selected_files
            ) or []
            image_paths = [
                str(item["stored_path"])
                for item in report_inputs
                if item.get("media_type") == "image" and item.get("stored_path")
            ]
            if not image_paths:
                print(result["reply"])
                continue
            state = service.start_case(
                session_id=session_id,
                case_id=f"case-{uuid4().hex[:12]}",
                image_paths=image_paths,
            )
            pending_case_id = state["case_id"]
            print(
                f"{result['reply']}\n"
                f"已创建病例：{pending_case_id}\n"
                f"状态：{state.get('status')}\n"
                "等待确认：诊断工具计划已生成，输入“继续”或“确认”开始执行。\n"
                f"计划：{json.dumps(state.get('diagnostic_plan') or {}, ensure_ascii=False)}"
            )
        else:
            print(result["reply"])


def _legacy_chat_loop(agent: ThyRGConversationalAgent) -> int:
    print("ThyroidXAgent chat. Type 'exit' to quit.")
    while True:
        try:
            message = input("> ")
        except EOFError:
            return 0
        if message.strip().lower() in {"exit", "quit"}:
            return 0
        print(agent.handle_user_message(message))


def _list_media(media_dir: Path) -> list[str]:
    return [
        str(path)
        for path in sorted(media_dir.iterdir())
        if _is_media_file(path)
    ]


def _list_images(image_dir: Path) -> list[str]:
    return [
        str(path)
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def _is_media_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in {*IMAGE_EXTENSIONS, *VIDEO_SUFFIXES}


def _agent(
    settings: Settings,
    runtime: ThyRGGraphRuntime,
    llm: LLMClient | None = None,
) -> ThyRGConversationalAgent:
    return build_conversational_agent(settings, runtime=runtime, llm=llm)


if __name__ == "__main__":
    raise SystemExit(main())
