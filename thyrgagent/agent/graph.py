"""LangGraph outer agent for contextual conversation and high-level actions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.graph import END, StateGraph

from thyrgagent.llm import LLMClient
from thyrgagent.nodule_analysis import NoduleAnalysisService
from thyrgagent.perception import ImagePerceptionService
from thyrgagent.video_inputs import VideoInputService

from .context import AgentContextAssembler
from .memory import ConversationStore
from .state import AgentAction, OuterAgentState


class OuterAgentRuntime:
    """Persistent outer agent that keeps expensive medical workflows explicit."""

    backend_name = "langgraph-outer-agent"

    def __init__(
        self,
        *,
        llm: LLMClient,
        memory: ConversationStore,
        context: AgentContextAssembler,
        perception: ImagePerceptionService | None = None,
        nodule_analysis: NoduleAnalysisService | None = None,
        video_inputs: VideoInputService | None = None,
    ):
        self.llm = llm
        self.memory = memory
        self.context_assembler = context
        self.perception = perception
        self.nodule_analysis = nodule_analysis
        self.video_inputs = video_inputs
        self.graph = self._build_graph()

    def invoke(
        self,
        *,
        session_id: str,
        message: str,
        selected_files: list[dict[str, Any]] | None = None,
        active_job_id: str | None = None,
        active_case_id: str | None = None,
        event_sink: Any | None = None,
    ) -> dict[str, Any]:
        state: OuterAgentState = {
            "session_id": session_id,
            "message": message.strip(),
            "selected_files": list(selected_files or []),
            "active_job_id": active_job_id,
            "active_case_id": active_case_id,
            "events": [],
            "event_sink": event_sink,
        }
        result = self.graph.invoke(state)
        return {
            "session_id": session_id,
            "reply": result["reply"],
            "action": _public_action(result["action"]),
            "events": result["events"],
            "context": _public_context(result["context"]),
        }

    def get_conversation(self, session_id: str) -> dict[str, Any]:
        return self.memory.load(session_id)

    def _build_graph(self):
        graph = StateGraph(OuterAgentState)
        graph.add_node("load_context", self._load_context)
        graph.add_node("decide_action", self._decide_action)
        graph.add_node("execute_action", self._execute_action)
        graph.add_node("generate_response", self._generate_response)
        graph.add_node("persist", self._persist)
        graph.set_entry_point("load_context")
        graph.add_edge("load_context", "decide_action")
        graph.add_edge("decide_action", "execute_action")
        graph.add_edge("execute_action", "generate_response")
        graph.add_edge("generate_response", "persist")
        graph.add_edge("persist", END)
        return graph.compile()

    def _load_context(self, state: OuterAgentState) -> dict[str, Any]:
        conversation = self.memory.load(state["session_id"])
        context = self.context_assembler.build(
            session_id=state["session_id"],
            selected_files=state.get("selected_files"),
            active_job_id=state.get("active_job_id"),
            active_case_id=state.get("active_case_id"),
        )
        event = _event(
            "context_loaded",
            "Read the active conversation, selected files, and session-owned case context.",
            {
                "history_messages": len(conversation["messages"]),
                "selected_file_count": context["selected_file_count"],
                "selected_image_count": context["selected_image_count"],
                "selected_video_count": context["selected_video_count"],
                "valid_image_count": sum(
                    1 for item in context.get("selected_files") or [] if item.get("image_valid") is True
                ),
                "file_warning_count": sum(
                    len(item.get("warnings") or []) for item in context.get("selected_files") or []
                ),
                "active_case_id": (context.get("active_case") or {}).get("case_id"),
            },
        )
        return {
            "history": conversation["messages"],
            "context": context,
            "events": _record_event(state, event),
        }

    def _decide_action(self, state: OuterAgentState) -> dict[str, Any]:
        action = self.llm.decide_agent_action(
            message=state["message"],
            history=state.get("history") or [],
            context=state["context"],
        )
        event = _event(
                "action_selected",
                action.reason_summary,
                {
                    "action": action.type,
                    "requires_confirmation": action.requires_confirmation,
                    "decision_source": action.decision_source,
                    "target_image_ids": action.target_image_ids,
                },
            )
        return {"action": action.model_dump(), "events": _record_event(state, event)}

    def _execute_action(self, state: OuterAgentState) -> dict[str, Any]:
        action = AgentAction.model_validate(state["action"])
        context = state["context"]
        case = context.get("active_case") or {}
        action_events: list[dict[str, Any]] = []
        if action.type == "inspect_context":
            result = {
                "selected_files": [_public_file(item) for item in context.get("selected_files") or []],
                "active_job": context.get("active_job"),
                "active_case": _case_summary(case),
            }
        elif action.type == "inspect_images":
            def on_perception_event(event: dict[str, Any]) -> None:
                action_events.append(event)
                sink = state.get("event_sink")
                if callable(sink):
                    sink(event)

            if self.perception is None:
                result = {
                    "success": False,
                    "error": "perception_unavailable",
                    "summary": {"image_count": 0, "regions": [], "nodule_candidate_count": 0},
                    "image_infos": {},
                }
            else:
                result = self.perception.inspect(
                    session_id=state["session_id"],
                    files=context.get("selected_files") or [],
                    event_sink=on_perception_event,
                )
        elif action.type == "analyze_nodule":
            def on_nodule_event(event: dict[str, Any]) -> None:
                action_events.append(event)
                sink = state.get("event_sink")
                if callable(sink):
                    sink(event)

            if self.nodule_analysis is None:
                result = {
                    "success": False,
                    "error": "nodule_analysis_unavailable",
                    "analyses": [],
                    "summary": {"analyzed_count": 0, "detected_count": 0, "classified_count": 0},
                }
            else:
                result = self.nodule_analysis.analyze(
                    session_id=state["session_id"],
                    files=context.get("selected_files") or [],
                    requested_image_ids=action.target_image_ids,
                    event_sink=on_nodule_event,
                )
        elif action.type == "prepare_video_inputs":
            def on_video_event(event: dict[str, Any]) -> None:
                action_events.append(event)
                sink = state.get("event_sink")
                if callable(sink):
                    sink(event)

            if self.video_inputs is None:
                result = {
                    "success": False,
                    "error": "video_processing_unavailable",
                    "summary": {"selected_frame_count": 0, "report_input_count": 0},
                }
            else:
                result = self.video_inputs.prepare(
                    session_id=state["session_id"],
                    files=context.get("selected_files") or [],
                    event_sink=on_video_event,
                )
            if not result.get("success"):
                action = action.model_copy(update={"requires_confirmation": False, "proposed_workflow": None})
        elif action.type == "summarize_report":
            result = {"case_id": case.get("case_id"), "report": case.get("report") or ""}
        elif action.type == "inspect_evidence":
            result = {
                "case_id": case.get("case_id"),
                "warnings": case.get("warnings") or [],
                "evidence_trace": case.get("evidence_trace") or [],
                "tool_result_keys": case.get("tool_result_keys") or [],
            }
        elif action.type == "offer_report_workflow":
            result = {
                "workflow": "thyroid-report-generation",
                "input_count": context.get("selected_file_count") or case.get("input_count") or 0,
                "confirmation_required": True,
            }
        else:
            result = {"available_context": _public_context(context)}
        event = _event(
            "action_completed",
            f"Completed high-level action: {action.type}.",
            _result_summary(result),
        )
        prior_events = [*(state.get("events") or []), *action_events]
        sink = state.get("event_sink")
        if callable(sink):
            sink(event)
        return {"action": action.model_dump(), "action_result": result, "events": [*prior_events, event]}

    def _generate_response(self, state: OuterAgentState) -> dict[str, Any]:
        action = AgentAction.model_validate(state["action"])

        def on_delta(delta: str, accumulated: str) -> None:
            sink = state.get("event_sink")
            if callable(sink):
                sink(
                    _event(
                        "response_delta",
                        "Agent response text updated.",
                        {"delta": delta, "text": accumulated},
                    )
                )

        reply = self.llm.generate_agent_response(
            message=state["message"],
            history=state.get("history") or [],
            context=state["context"],
            action=action,
            action_result=_llm_action_result(state.get("action_result") or {}),
            on_delta=on_delta,
        )
        event = _event(
            "response_generated",
            "Agent response generated.",
            {"character_count": len(reply)},
        )
        return {"reply": reply, "events": _record_event(state, event)}

    def _persist(self, state: OuterAgentState) -> dict[str, Any]:
        self.memory.append_exchange(
            state["session_id"],
            user_message=state["message"],
            assistant_message=state["reply"],
            action=state["action"],
            context_summary=_public_context(state["context"]),
            events=state.get("events") or [],
        )
        return {}


def _event(event_type: str, summary: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": event_type,
        "summary": summary,
        "payload": payload,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _record_event(state: OuterAgentState, event: dict[str, Any]) -> list[dict[str, Any]]:
    sink = state.get("event_sink")
    if callable(sink):
        sink(event)
    return [*(state.get("events") or []), event]


def _case_summary(case: dict[str, Any]) -> dict[str, Any] | None:
    if not case:
        return None
    return {
        "case_id": case.get("case_id"),
        "status": case.get("status"),
        "input_count": case.get("input_count"),
        "image_info_count": case.get("image_info_count"),
        "regions": case.get("regions") or [],
        "nodule_candidate_count": case.get("nodule_candidate_count"),
        "report_available": case.get("report_available"),
        "tool_result_keys": case.get("tool_result_keys") or [],
    }


def _public_context(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "selected_file_count": context.get("selected_file_count", 0),
        "selected_image_count": context.get("selected_image_count", 0),
        "selected_video_count": context.get("selected_video_count", 0),
        "selected_files": [_public_file(item) for item in context.get("selected_files") or []],
        "job_count": context.get("job_count", 0),
        "active_job": context.get("active_job"),
        "active_case": _case_summary(context.get("active_case") or {}),
        "capabilities": context.get("capabilities") or [],
    }


def _public_file(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if key != "stored_path"}


def _llm_action_result(result: dict[str, Any]) -> dict[str, Any]:
    return _strip_internal_paths(result)


def _strip_internal_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_internal_paths(item)
            for key, item in value.items()
            if key not in {"path", "original_path", "roi_path", "stored_path"}
        }
    if isinstance(value, list):
        return [_strip_internal_paths(item) for item in value]
    return value


def _result_summary(result: dict[str, Any]) -> dict[str, Any]:
    summary = {
        "keys": sorted(result.keys()),
        "input_count": result.get("input_count"),
        "case_id": result.get("case_id") or (result.get("active_case") or {}).get("case_id"),
    }
    if isinstance(result.get("selected_files"), list):
        summary["selected_file_count"] = len(result["selected_files"])
        summary["valid_image_count"] = sum(
            1 for item in result["selected_files"] if item.get("image_valid") is True
        )
    return summary


def _public_action(action: dict[str, Any]) -> dict[str, Any]:
    public = {
        "type": action.get("type"),
        "reason_summary": action.get("reason_summary"),
        "requires_confirmation": bool(action.get("requires_confirmation")),
        "proposed_workflow": action.get("proposed_workflow"),
    }
    if action.get("target_image_ids"):
        public["target_image_ids"] = list(action["target_image_ids"])
    return public
