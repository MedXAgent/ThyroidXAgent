"""Launch the ThyRGAgent Gradio debug app."""

from __future__ import annotations

import argparse

from .config import Settings, load_settings
from .ui.gradio_app import ThyRGDebugAppService, create_debug_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ThyRGAgent Gradio debug app")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8585)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--tool-backend", choices=["mock", "replay", "local", "http"], default=None)
    parser.add_argument("--replay-dir", default=None)
    parser.add_argument("--http-tool-base-url", default=None)
    return parser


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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = _settings_from_args(args)
    service = ThyRGDebugAppService(settings=settings)
    demo = create_debug_demo(service)
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
