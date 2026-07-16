"""Shared MedRAX-style runtime builders for ThyRGAgent entrypoints."""

from __future__ import annotations

from .agent.agent import ThyRGConversationalAgent
from .config import Settings
from .graph import ThyRGGraphRuntime
from .llm import LLMClient
from .memory import JsonMemoryStore
from .tool_clients.base import ToolClient
from .tool_clients.local import LocalToolClient
from .tool_clients.mock import MockToolClient
from .tool_clients.replay import ReplayToolClient
from .tool_clients.http import HttpToolClient
from .tool_clients.tage_config import build_tage_tool_config
from .tools.thyrg_report import ThyRGReportWorkflowTool


def build_tool_client(settings: Settings) -> ToolClient:
    if settings.tool_backend == "local":
        return LocalToolClient(build_tage_tool_config(settings))
    if settings.tool_backend == "replay":
        if not settings.replay_dir:
            raise ValueError("replay_dir is required for replay tool backend")
        return ReplayToolClient(settings.replay_dir)
    if settings.tool_backend == "http":
        if not settings.http_tool_base_url:
            raise ValueError("http_tool_base_url is required for http tool backend")
        return HttpToolClient(settings.http_tool_base_url)
    return MockToolClient()


def build_graph_runtime(settings: Settings, tools: ToolClient | None = None) -> ThyRGGraphRuntime:
    memory = JsonMemoryStore(settings.data_dir)
    return ThyRGGraphRuntime(memory=memory, tools=tools or build_tool_client(settings))


def build_report_tool(runtime: ThyRGGraphRuntime) -> ThyRGReportWorkflowTool:
    return ThyRGReportWorkflowTool(runtime=runtime)


def build_conversational_agent(
    settings: Settings,
    runtime: ThyRGGraphRuntime | None = None,
    llm: LLMClient | None = None,
) -> ThyRGConversationalAgent:
    runtime = runtime or build_graph_runtime(settings)
    return ThyRGConversationalAgent(
        llm=llm or LLMClient(settings),
        tools=[build_report_tool(runtime)],
    )
