"""LangGraph runtime for the reconstructed ThyRGAgent workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langgraph.graph import END, StateGraph

from .memory import JsonMemoryStore
from .state import ThyRGAgentState, new_state
from .tool_clients.base import ToolClient
from .tool_clients.mock import MockToolClient


class ThyRGGraphRuntime:
    """Run the thyroid report workflow with human-in-the-loop pauses."""

    backend_name = "langgraph"

    def __init__(self, memory: JsonMemoryStore, tools: ToolClient | None = None):
        self.memory = memory
        self.tools = tools or MockToolClient()
        self._preapproval_graph = self._build_preapproval_graph()
        self._postapproval_graph = self._build_postapproval_graph()

    def start_case(
        self,
        session_id: str,
        image_paths: list[str],
        case_id: str | None = None,
        message: str = "",
        report_template_profile: str = "default",
    ) -> ThyRGAgentState:
        state = new_state(session_id=session_id, case_id=case_id or f"case-{uuid4().hex[:12]}")
        self.memory.reset_case_events(state["case_id"], "tool_calls.jsonl")
        state["input_images"] = list(image_paths)
        state["report_template_profile"] = report_template_profile
        if message:
            state["messages"].append({"role": "user", "content": message})
        state = self._preapproval_graph.invoke(state)
        self.memory.save_case(state)
        return state

    def resume_case(self, case_id: str, human_action: dict[str, Any]) -> ThyRGAgentState:
        state = self.memory.load_case(case_id)
        state["human_decisions"].append(dict(human_action))

        pending = state.get("pending_human_action") or {}
        if human_action.get("action") != "approve":
            state["status"] = "awaiting_human"
            node = pending.get("node", human_action.get("node", "unknown"))
            state["errors"].append({"node": node, "message": f"human rejected {node}"})
            self.memory.save_case(state)
            return state

        state["pending_human_action"] = None
        state = self._postapproval_graph.invoke(state)
        self.memory.save_case(state)
        return state

    def _build_preapproval_graph(self):
        graph = StateGraph(ThyRGAgentState)
        graph.add_node("collect_images", self._collect_images)
        graph.add_node("preprocess", self._preprocess)
        graph.add_node("plan_tools", self._plan_tools)
        graph.add_node("confirm_plan", self._confirm_plan)
        graph.set_entry_point("collect_images")
        graph.add_edge("collect_images", "preprocess")
        graph.add_edge("preprocess", "plan_tools")
        graph.add_edge("plan_tools", "confirm_plan")
        graph.add_edge("confirm_plan", END)
        return graph.compile()

    def _build_postapproval_graph(self):
        graph = StateGraph(ThyRGAgentState)
        graph.add_node("execute_tools", self._execute_tools)
        graph.add_node("aggregate_facts", self._aggregate_facts)
        graph.add_node("validate_facts", self._validate_facts)
        graph.add_node("generate_report", self._generate_report)
        graph.add_node("finalize", self._finalize)
        graph.set_entry_point("execute_tools")
        graph.add_edge("execute_tools", "aggregate_facts")
        graph.add_edge("aggregate_facts", "validate_facts")
        graph.add_edge("validate_facts", "generate_report")
        graph.add_edge("generate_report", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def _record_tool_call(
        self,
        state: ThyRGAgentState,
        name: str,
        args: dict[str, Any],
        output: Any,
        status: str = "ok",
    ) -> None:
        case_id = state.get("case_id")
        if not case_id:
            return
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "name": name,
            "args": args,
            "status": status,
            "output_summary": _summarize_for_log(output),
        }
        self.memory.append_case_event(case_id, "tool_calls.jsonl", event)

    def _collect_images(self, state: ThyRGAgentState) -> dict[str, Any]:
        if not state.get("input_images"):
            state["warnings"].append({"node": "collect_images", "message": "no input images provided"})
        state["status"] = "images_collected"
        return state

    def _preprocess(self, state: ThyRGAgentState) -> dict[str, Any]:
        image_infos = self.tools.preprocess(state)
        self._record_tool_call(
            state,
            "preprocess",
            {"input_images": list(state.get("input_images") or [])},
            image_infos,
        )
        state["image_infos"] = image_infos
        state["status"] = "preprocessed"
        state["evidence_trace"].append(
            {"source": "preprocess", "field": "image_infos", "value": list(image_infos.keys())}
        )
        return state

    def _plan_tools(self, state: ThyRGAgentState) -> dict[str, Any]:
        plan = getattr(self.tools, "plan", None)
        if callable(plan):
            state["diagnostic_plan"] = plan(state)
            self._record_tool_call(
                state,
                "plan_tools",
                {"image_info_count": len(state.get("image_infos") or {})},
                state["diagnostic_plan"],
            )
            state["status"] = "planned"
            return state

        image_infos = state.get("image_infos") or {}
        nodule_images = [
            image_id for image_id, info in image_infos.items() if info.get("has_nodule") is True
        ]
        neck_images = [
            image_id for image_id, info in image_infos.items() if info.get("region") == "NK"
        ]
        gland_images = [
            image_id for image_id, info in image_infos.items() if info.get("region") in {"LL", "ML", "LR", "MR", "M"}
        ]
        tasks: list[dict[str, Any]] = [
            {"tool": "gland_caption", "target": "auto_select", "description": "生成甲状腺腺体描述"},
            {"tool": "gland_measure", "target": gland_images, "description": "测量甲状腺腺体尺寸"},
        ]
        if nodule_images:
            tasks.extend(
                [
                    {"tool": "nodule_segment", "target": nodule_images, "description": "结节分割"},
                    {"tool": "spacing_predict", "target": nodule_images, "description": "像素间距预测"},
                    {"tool": "tirads_classifier", "target": nodule_images, "description": "TIRADS 特征分类"},
                    {"tool": "nodule_fusion", "target": "nodule_detected", "description": "结节融合"},
                ]
            )
        if neck_images:
            tasks.append({"tool": "nkl_detector", "target": neck_images, "description": "颈部淋巴结检测"})
        state["diagnostic_plan"] = {"stages": [{"stage_id": 1, "stage_name": "mock diagnostic plan", "tasks": tasks}]}
        self._record_tool_call(
            state,
            "plan_tools",
            {"image_info_count": len(image_infos)},
            state["diagnostic_plan"],
        )
        state["status"] = "planned"
        return state

    def _confirm_plan(self, state: ThyRGAgentState) -> dict[str, Any]:
        state["pending_human_action"] = {
            "node": "confirm_plan",
            "prompt": "Approve diagnostic tool execution plan?",
            "plan": state.get("diagnostic_plan", {}),
        }
        state["status"] = "awaiting_human"
        return state

    def _execute_tools(self, state: ThyRGAgentState) -> dict[str, Any]:
        execute_plan = getattr(self.tools, "execute_plan", None)
        if callable(execute_plan):
            results = execute_plan(state)
            self._record_tool_call(
                state,
                "execute_tools",
                {"plan": state.get("diagnostic_plan") or {}},
                results,
            )
            state["tool_results"] = results
            state["status"] = "tools_executed"
            state["evidence_trace"].append(
                {"source": "tools", "field": "tool_results", "value": sorted(results.keys())}
            )
            return state

        image_infos = state.get("image_infos") or {}
        all_ids = list(image_infos.keys())
        nodule_ids = [image_id for image_id, info in image_infos.items() if info.get("has_nodule") is True]
        neck_ids = [image_id for image_id, info in image_infos.items() if info.get("region") == "NK"]
        gland_ids = [image_id for image_id, info in image_infos.items() if info.get("region") in {"LL", "ML", "LR", "MR", "M"}]

        results: dict[str, Any] = {}
        results["gland_caption"] = self.tools.gland_caption(state, all_ids[:2])
        results["gland_measure"] = self.tools.gland_measure(state, gland_ids)
        if nodule_ids:
            results["nodule_segment"] = self.tools.nodule_segment(state, nodule_ids)
            results["spacing_predict"] = self.tools.spacing_predict(state, nodule_ids)
            results["tirads_classifier"] = self.tools.tirads_classifier(state, nodule_ids)
            results["nodule_fusion"] = self.tools.nodule_fusion({**state, "tool_results": results})
        if neck_ids:
            results["nkl_detector"] = self.tools.nkl_detector(state, neck_ids)

        self._record_tool_call(
            state,
            "execute_tools",
            {"plan": state.get("diagnostic_plan") or {}},
            results,
        )
        state["tool_results"] = results
        state["status"] = "tools_executed"
        state["evidence_trace"].append({"source": "tools", "field": "tool_results", "value": sorted(results.keys())})
        return state

    def _aggregate_facts(self, state: ThyRGAgentState) -> dict[str, Any]:
        tool_results = state.get("tool_results") or {}
        fusion = tool_results.get("nodule_fusion") or tool_results.get("fusion_result") or {}
        gland_caption = tool_results.get("gland_caption") or {}
        gland_measure = tool_results.get("gland_measure") or tool_results.get("gland_measure_result") or {}
        nkl_results = tool_results.get("nkl_detector") or tool_results.get("nkl_results") or []
        facts = {
            "gland": {"caption": gland_caption.get("caption", "")},
            "measurements": gland_measure,
            "nodules": fusion.get("fused_nodules", []),
            "lymph_nodes": {
                "abnormal_detected": any(item.get("has_lymph_node") for item in nkl_results),
                "items": nkl_results,
            },
        }
        state["facts"] = facts
        state["evidence_trace"].append({"source": "aggregate_facts", "field": "facts.nodules", "value": facts["nodules"]})
        state["status"] = "facts_aggregated"
        return state

    def _validate_facts(self, state: ThyRGAgentState) -> dict[str, Any]:
        facts = state.get("facts") or {}
        if not facts.get("gland", {}).get("caption"):
            state["warnings"].append({"node": "validate_facts", "message": "missing gland caption"})
        state["status"] = "facts_validated"
        return state

    def _generate_report(self, state: ThyRGAgentState) -> dict[str, Any]:
        generate_report = getattr(self.tools, "generate_report", None)
        if callable(generate_report):
            report = generate_report(state)
            self._record_tool_call(
                state,
                "generate_report",
                {
                    "tool_result_keys": sorted((state.get("tool_results") or {}).keys()),
                    "report_template_profile": state.get("report_template_profile"),
                },
                report,
            )
            state["report_draft"] = report
            state["report_final"] = report
            state["status"] = "report_generated"
            state["evidence_trace"].append(
                {
                    "source": "generate_report",
                    "field": "report_template_profile",
                    "value": state.get("report_template_profile"),
                }
            )
            return state

        facts = state.get("facts") or {}
        gland_caption = facts.get("gland", {}).get("caption") or "甲状腺腺体描述缺失。"
        nodules = facts.get("nodules") or []
        sections = ["超声所见：", gland_caption]
        for nodule in nodules:
            size = nodule.get("size") or {}
            size_text = ""
            if "horizontal_mm" in size and "vertical_mm" in size:
                size_text = f"，大小约{size['horizontal_mm']}×{size['vertical_mm']}mm"
            region = {"left": "左叶", "right": "右叶"}.get(nodule.get("region"), "甲状腺")
            sections.append(f"甲状腺{region}见结节{size_text}。")
        sections.append("双侧颈部未见明显异常淋巴结回声。")
        sections.append("\n超声提示：")
        if nodules:
            sections.append("甲状腺结节，建议结合临床随诊。")
        else:
            sections.append("甲状腺未见明显异常结节。")
        report = "\n".join(sections)
        self._record_tool_call(
            state,
            "generate_report",
            {"fact_keys": sorted((state.get("facts") or {}).keys())},
            report,
        )
        state["report_draft"] = report
        state["report_final"] = report
        state["status"] = "report_generated"
        return state

    def _finalize(self, state: ThyRGAgentState) -> dict[str, Any]:
        state["pending_human_action"] = None
        state["status"] = "finalized"
        return state


def _summarize_for_log(value: Any) -> Any:
    if isinstance(value, dict):
        return {"type": "dict", "keys": sorted(str(key) for key in value.keys())}
    if isinstance(value, list):
        return {"type": "list", "length": len(value)}
    if isinstance(value, str):
        return {"type": "str", "length": len(value)}
    return {"type": type(value).__name__}
