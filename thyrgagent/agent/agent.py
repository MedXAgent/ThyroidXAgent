"""MedRAX-style outer conversational agent for ThyRGAgent."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool

from thyrgagent.agent.state import AgentMessage, ToolCallLog
from thyrgagent.llm import LLMClient


class ThyRGConversationalAgent:
    """Conversation layer that routes report requests to constrained tools."""

    def __init__(self, llm: LLMClient, tools: list[BaseTool]):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.messages: list[AgentMessage] = []
        self.tool_logs: list[ToolCallLog] = []
        self.pending_case_id: str | None = None

    def handle_user_message(self, message: str) -> str:
        self.messages.append({"role": "user", "content": message})

        if self.pending_case_id and _is_approval_message(message):
            reply = self._resume_pending_case()
            self.messages.append({"role": "assistant", "content": reply})
            return reply

        intent = self.llm.classify_intent(message)
        if self.pending_case_id and intent.intent in {"continue_case", "approve_step"}:
            reply = self._resume_pending_case()
            self.messages.append({"role": "assistant", "content": reply})
            return reply

        if intent.intent == "generate_report":
            reply = self._start_report_case(intent.case_input.image_dir)
            self.messages.append({"role": "assistant", "content": reply})
            return reply

        reply = self.llm.generate_reply(message)
        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def _start_report_case(self, image_dir: str | None) -> str:
        if not image_dir:
            return "请提供图片目录，例如：帮我生成甲状腺超声报告，图片在 /path/to/images"
        tool = self._report_tool()
        args = {"action": "start", "image_dir": image_dir}
        result = tool.invoke(args)
        self._log_tool_call(tool.name, args, result)
        if result.get("error"):
            return str(result["error"])
        self.pending_case_id = result.get("case_id")
        return (
            f"已创建病例：{result.get('case_id')}\n"
            f"状态：{result.get('status')}\n"
            "等待确认：工具执行计划已生成，输入“继续”或“确认”开始执行。\n"
            f"计划：{result.get('plan_summary', '')}"
        )

    def _resume_pending_case(self) -> str:
        if not self.pending_case_id:
            return "当前没有等待确认的病例。"
        tool = self._report_tool()
        args = {"action": "resume", "case_id": self.pending_case_id, "approve": True}
        result = tool.invoke(args)
        self._log_tool_call(tool.name, args, result)
        if result.get("error"):
            return str(result["error"])
        self.pending_case_id = None
        report = result.get("report_final") or ""
        return report or f"病例状态：{result.get('status')}"

    def _report_tool(self) -> BaseTool:
        if "thyrg_report_workflow" not in self.tools:
            raise KeyError("thyrg_report_workflow tool is not registered")
        return self.tools["thyrg_report_workflow"]

    def _log_tool_call(self, name: str, args: dict[str, Any], content: dict[str, Any]) -> None:
        self.tool_logs.append(
            {
                "timestamp": datetime.now().isoformat(),
                "name": name,
                "args": dict(args),
                "content": dict(content),
            }
        )


def _is_approval_message(message: str) -> bool:
    return message.strip().lower() in {"继续", "确认", "开始", "approve", "yes", "y", "ok"}
