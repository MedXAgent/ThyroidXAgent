"""Runtime state helpers for ThyRGAgent workflows."""

from __future__ import annotations

from typing import Any, TypedDict


class ThyRGAgentState(TypedDict, total=False):
    session_id: str
    case_id: str
    messages: list[dict[str, Any]]
    user_intent: dict[str, Any]
    input_images: list[str]
    image_infos: dict[str, Any]
    diagnostic_plan: dict[str, Any]
    tool_results: dict[str, Any]
    report_template_profile: str
    facts: dict[str, Any]
    warnings: list[dict[str, Any]]
    evidence_trace: list[dict[str, Any]]
    report_draft: str
    report_final: str
    pending_human_action: dict[str, Any] | None
    human_decisions: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    status: str


def new_state(session_id: str, case_id: str) -> ThyRGAgentState:
    """Create an isolated case state."""

    return {
        "session_id": session_id,
        "case_id": case_id,
        "messages": [],
        "user_intent": {},
        "input_images": [],
        "image_infos": {},
        "diagnostic_plan": {},
        "tool_results": {},
        "report_template_profile": "default",
        "facts": {},
        "warnings": [],
        "evidence_trace": [],
        "report_draft": "",
        "report_final": "",
        "pending_human_action": None,
        "human_decisions": [],
        "errors": [],
        "status": "initialized",
    }
