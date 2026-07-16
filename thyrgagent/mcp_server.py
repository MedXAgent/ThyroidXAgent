"""Workflow MCP server for the reusable ThyRG report-generation contract."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

from .config import Settings, load_settings
from .report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE
from .runtime import build_graph_runtime
from .workflow_api_client import WorkflowApiClient
from .workflow_service import WorkflowError, WorkflowService


def require_fastmcp():
    try:
        from mcp.server.fastmcp import FastMCP
    except Exception as exc:
        raise RuntimeError("MCP is not installed. Install it with: python -m pip install mcp") from exc
    return FastMCP


def create_mcp_server(
    service: Any | None = None,
    settings: Settings | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
):
    FastMCP = require_fastmcp()
    service = service or _workflow_backend(settings or load_settings())
    server = FastMCP(
        "ThyroidXAgent Workflow MCP",
        instructions=(
            "Use these tools to run the constrained ThyroidXAgent thyroid ultrasound report workflow. "
            "Do not invent image findings; retrieve report and evidence from workflow outputs."
        ),
        host=host,
        port=port,
    )

    @server.tool(name="thyrg_start_case")
    def thyrg_start_case(
        session_id: str = "mcp-session",
        case_id: str | None = None,
        image_dir: str | None = None,
        image_paths: list[str] | None = None,
        overwrite: bool = False,
        report_template_profile: str = DEFAULT_REPORT_TEMPLATE_PROFILE,
    ) -> dict[str, Any]:
        return _service_result(
            "case",
            lambda: service.start_case(
                session_id=session_id,
                case_id=case_id,
                image_dir=image_dir,
                image_paths=image_paths or [],
                overwrite=overwrite,
                report_template_profile=report_template_profile,
            ),
        )

    @server.tool(name="thyrg_prepare_case_inputs")
    def thyrg_prepare_case_inputs(
        source_paths: list[str],
        session_id: str = "mcp-session",
        case_id: str | None = None,
        note: str = "",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        return _service_result(
            "case_input",
            lambda: service.prepare_case_inputs(
                session_id=session_id,
                case_id=case_id,
                files=_read_source_files(source_paths),
                note=note,
                overwrite=overwrite,
            ),
        )

    @server.tool(name="thyrg_get_case")
    def thyrg_get_case(case_id: str) -> dict[str, Any]:
        return _service_result("case", lambda: service.get_case(case_id))

    @server.tool(name="thyrg_get_status")
    def thyrg_get_status(case_id: str) -> dict[str, Any]:
        return _service_result("status", lambda: service.get_status(case_id))

    @server.tool(name="thyrg_get_plan")
    def thyrg_get_plan(case_id: str) -> dict[str, Any]:
        return _service_result("plan", lambda: service.get_plan(case_id))

    @server.tool(name="thyrg_approve_plan")
    def thyrg_approve_plan(case_id: str, reason: str = "mcp approval") -> dict[str, Any]:
        return _service_result("case", lambda: service.approve_plan(case_id, reason=reason))

    @server.tool(name="thyrg_get_report")
    def thyrg_get_report(case_id: str) -> dict[str, Any]:
        return _service_result("report", lambda: service.get_report(case_id))

    @server.tool(name="thyrg_get_evidence")
    def thyrg_get_evidence(case_id: str) -> dict[str, Any]:
        return _service_result("evidence", lambda: service.get_evidence(case_id))

    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ThyroidXAgent Workflow MCP server")
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--tool-backend", choices=["mock", "replay", "local", "http"], default=None)
    parser.add_argument("--replay-dir", default=None)
    parser.add_argument("--http-tool-base-url", default=None)
    parser.add_argument("--workflow-api-base-url", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = _settings_from_args(args)
    server = create_mcp_server(settings=settings, host=args.host, port=args.port)
    server.run(transport=args.transport)
    return 0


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
        workflow_api_base_url=args.workflow_api_base_url or base.workflow_api_base_url,
        gpu_service_max_concurrency=base.gpu_service_max_concurrency,
        gpu_service_request_timeout_seconds=base.gpu_service_request_timeout_seconds,
    )


def _workflow_backend(settings: Settings):
    if settings.workflow_api_base_url:
        return WorkflowApiClient(settings.workflow_api_base_url)
    return WorkflowService(build_graph_runtime(settings))


def _service_result(key: str, call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return _json_safe({"ok": True, key: call()})
    except WorkflowError as exc:
        return _json_safe({
            "ok": False,
            "error": {
                "code": exc.code,
                "message": exc.message,
                "case_id": exc.case_id,
                "status_code": exc.status_code,
            },
        })


def _read_source_files(source_paths: list[str]) -> list[tuple[str, bytes]]:
    files = []
    for source_path in source_paths:
        path = Path(source_path).expanduser()
        files.append((path.name, path.read_bytes()))
    return files


def _json_safe(value: Any) -> Any:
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


if __name__ == "__main__":
    raise SystemExit(main())
