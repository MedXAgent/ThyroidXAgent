"""Message-based state helpers for the conversational agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class AgentMessage(TypedDict):
    role: str
    content: str


class ToolCallLog(TypedDict):
    timestamp: str
    name: str
    args: dict[str, Any]
    content: dict[str, Any]


AgentActionType = Literal[
    "answer",
    "inspect_context",
    "inspect_images",
    "analyze_nodule",
    "prepare_video_inputs",
    "summarize_report",
    "inspect_evidence",
    "offer_report_workflow",
    "ask_clarification",
]


class AgentAction(BaseModel):
    """Auditable high-level decision made by the outer conversational agent."""

    model_config = ConfigDict(extra="ignore")

    type: AgentActionType = "answer"
    reason_summary: str = "The request can be answered directly."
    requires_confirmation: bool = False
    proposed_workflow: str | None = None
    target_image_ids: list[str] = Field(default_factory=list)
    decision_source: Literal["llm", "fallback"] = "llm"


class OuterAgentState(TypedDict, total=False):
    session_id: str
    message: str
    active_job_id: str | None
    active_case_id: str | None
    selected_files: list[dict[str, Any]]
    history: list[dict[str, Any]]
    context: dict[str, Any]
    action: dict[str, Any]
    action_result: dict[str, Any]
    reply: str
    events: list[dict[str, Any]]
    event_sink: Any
