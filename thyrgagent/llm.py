"""LLM adapter for intent routing and later planning/report assistance."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from openai import OpenAI

from .agent.state import AgentAction
from .config import Settings
from .regions import format_region_codes, region_prompt_guide
from .schemas import CaseInput, Intent


logger = logging.getLogger(__name__)


class LLMClient:
    """OpenAI-compatible LLM client with deterministic local fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: OpenAI | None = None

    def __repr__(self) -> str:
        has_key = bool(self.settings.llm_api_key)
        return (
            "LLMClient("
            f"provider={self.settings.llm_provider!r}, "
            f"base_url={self.settings.llm_base_url!r}, "
            f"model={self.settings.llm_model!r}, "
            f"api_key={'****' if has_key else None!r}"
            ")"
        )

    def classify_intent(self, message: str) -> Intent:
        """Return a structured intent for a user message."""

        if not self.settings.llm_api_key:
            return self._fallback_classify(message)
        return self._classify_with_api(message)

    def generate_reply(self, message: str) -> str:
        """Generate a normal conversational reply for non-workflow messages."""

        if not self.settings.llm_api_key:
            return self._fallback_reply(message)
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are ThyroidXAgent, a concise Chinese conversational assistant for "
                        "thyroid ultrasound report workflows. Answer normal questions naturally. "
                        "Do not invent medical image findings; for report generation ask for images."
                    ),
                },
                {"role": "user", "content": message},
            ],
            temperature=0.3,
        )
        return (response.choices[0].message.content or "").strip()

    def decide_agent_action(
        self,
        *,
        message: str,
        history: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> AgentAction:
        """Choose one auditable high-level action for the outer LangGraph agent."""

        if not self.settings.llm_api_key:
            return self._fallback_agent_action(message, context)
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.settings.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are the action router for ThyroidXAgent. Select exactly one high-level action: "
                            "answer, inspect_context, inspect_images, analyze_nodule, prepare_video_inputs, summarize_report, inspect_evidence, "
                            "offer_report_workflow, or ask_clarification. Return JSON with keys type, "
                            "reason_summary, requires_confirmation, proposed_workflow, target_image_ids. Use conversation "
                            "history and current session context. Never claim to inspect pixels that are only "
                            "browser-selected metadata. A report request should offer the constrained "
                            "thyroid-report-generation workflow and require confirmation; never start it "
                            "inside chat. Use inspect_context for file presence and metadata questions such as "
                            "whether uploads are visible. Use inspect_images only when the user asks for pixel-level "
                            "ultrasound priors such as ROI, anatomical region/view, CDFI/blood flow, preprocessing, "
                            "or whether nodule candidates are present. Use analyze_nodule when the user asks for "
                            "focused candidate characterization such as segmentation, size, composition, echogenicity, "
                            "margin, shape, echogenic foci/calcification, malignancy probability, or TI-RADS features. "
                            "Put explicitly referenced image identifiers in target_image_ids; otherwise use an empty list "
                            "so the tool can resolve current candidates. Use prepare_video_inputs when uploaded videos must be converted "
                            "into region-diverse "
                            "keyframes. If the user requests a report from video, set proposed_workflow to "
                            "thyroid-report-generation and requires_confirmation to true; the conversion runs first, "
                            "while report execution still waits for an explicit workflow start. Keep reason_summary "
                            "to one observable sentence and do not expose private chain-of-thought."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "recent_history": _compact_history(history),
                                "message": message,
                                "context": _compact_context(context),
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            logger.warning("outer-agent action routing fell back after %s", type(exc).__name__)
            return self._fallback_agent_action(message, context)
        try:
            data = json.loads(response.choices[0].message.content or "{}")
            action = AgentAction.model_validate(data)
        except (json.JSONDecodeError, ValueError):
            return self._fallback_agent_action(message, context)
        video_count = int(context.get("selected_video_count") or 0)
        image_count = int(context.get("selected_image_count") or 0)
        if video_count and action.type == "offer_report_workflow":
            action = AgentAction(
                type="prepare_video_inputs",
                reason_summary="Video input must be converted into report-ready image keyframes first.",
                requires_confirmation=True,
                proposed_workflow="thyroid-report-generation",
                decision_source="llm",
            )
        elif video_count and not image_count and action.type in {"inspect_images", "analyze_nodule"}:
            action = AgentAction(
                type="prepare_video_inputs",
                reason_summary="Pixel-level video analysis requires region-aware keyframe extraction first.",
                decision_source="llm",
            )
        if action.type == "offer_report_workflow":
            return action.model_copy(
                update={
                    "requires_confirmation": True,
                    "proposed_workflow": "thyroid-report-generation",
                }
            )
        if action.type == "prepare_video_inputs":
            if action.proposed_workflow == "thyroid-report-generation":
                return action.model_copy(update={"requires_confirmation": True})
            return action.model_copy(update={"requires_confirmation": False, "proposed_workflow": None})
        return action.model_copy(update={"proposed_workflow": None})

    def generate_agent_response(
        self,
        *,
        message: str,
        history: list[dict[str, Any]],
        context: dict[str, Any],
        action: AgentAction,
        action_result: dict[str, Any],
        on_delta: Callable[[str, str], None] | None = None,
    ) -> str:
        """Generate a context-grounded response after the selected action has run."""

        if not self.settings.llm_api_key or action.decision_source == "fallback":
            fallback = self._fallback_agent_response(message, history, context, action, action_result)
            if on_delta:
                on_delta(fallback, fallback)
            return fallback
        client = self._get_client()
        messages = [
            {
                "role": "system",
                "content": (
                    "You are ThyroidXAgent, an industrial thyroid-ultrasound workflow assistant. "
                    "Answer in the user's language, use conversation and session context, and be "
                    "concise but useful. Never invent image findings. Distinguish browser-selected "
                    "file metadata from images already processed by tools. If a constrained report "
                    "workflow is proposed, explain that it will preprocess images, design a plan, "
                    "pause for approval, execute GPU tools, and produce evidence-backed review output. "
                    "When selected_action.type is offer_report_workflow, state explicitly that the workflow "
                    "has not started and that no preprocessing or GPU tool execution has begun. Tell the user "
                    "to use the Start Report Workflow action to create the job; never imply that a chat reply "
                    "started, queued, or is currently running the workflow. "
                    "Do not reveal private chain-of-thought; mention only observable actions and evidence."
                    " When video keyframes were prepared, explain the selected frame count and regions, and only "
                    "offer the constrained report workflow when proposed_workflow is present."
                    " Never promise a future image analysis as though it ran. For analyze_nodule, describe only fields "
                    "present in action_result and state clearly when a feature is unavailable. "
                    f"Interpret preprocessing region codes exactly as follows: {region_prompt_guide()}. "
                    "M may represent bilateral glands in one transverse frame or an isthmus view; "
                    "use the available image/tool evidence instead of forcing either interpretation. "
                    "Never collapse LL/LR into generic lobe labels."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "recent_history": _compact_history(history),
                        "message": message,
                        "selected_action": action.model_dump(),
                        "action_result": action_result,
                        "context": _compact_context(context),
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        try:
            if on_delta:
                stream = client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    temperature=0.25,
                    stream=True,
                )
                chunks: list[str] = []
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content or ""
                    if not delta:
                        continue
                    chunks.append(delta)
                    on_delta(delta, "".join(chunks))
                text = "".join(chunks).strip()
                if text:
                    return text
                fallback = self._fallback_agent_response(message, history, context, action, action_result)
                on_delta(fallback, fallback)
                return fallback
            response = client.chat.completions.create(
                model=self.settings.llm_model,
                messages=messages,
                temperature=0.25,
            )
        except Exception as exc:
            logger.warning("outer-agent response generation fell back after %s", type(exc).__name__)
            fallback = self._fallback_agent_response(message, history, context, action, action_result)
            if on_delta:
                on_delta(fallback, fallback)
            return fallback
        text = (response.choices[0].message.content or "").strip()
        return text or self._fallback_agent_response(message, history, context, action, action_result)

    def _classify_with_api(self, message: str) -> Intent:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You classify ThyroidXAgent user messages. Return only JSON with keys: "
                        "intent, case_input, requires_human_confirmation, parameters."
                    ),
                },
                {"role": "user", "content": message},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        return self._intent_from_api_data(message, data)

    def _intent_from_api_data(self, message: str, data: dict[str, Any]) -> Intent:
        """Normalize permissive LLM JSON into the stricter Intent schema."""

        normalized = dict(data or {})
        if not isinstance(normalized.get("case_input"), dict):
            normalized["case_input"] = {}
        if not isinstance(normalized.get("parameters"), dict):
            normalized["parameters"] = {}
        if not normalized.get("intent"):
            normalized["intent"] = "unknown"
        if not isinstance(normalized.get("requires_human_confirmation"), bool):
            normalized["requires_human_confirmation"] = False
        if normalized.get("intent") == "generate_report" and not normalized["case_input"].get("image_dir"):
            image_dir = _extract_image_dir(message)
            if image_dir:
                normalized["case_input"]["image_dir"] = image_dir
        return Intent(message=message, **normalized)

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url.rstrip("/"),
                timeout=self.settings.llm_request_timeout_seconds,
                max_retries=0,
            )
        return self._client

    @staticmethod
    def _fallback_classify(message: str) -> Intent:
        text = message.strip()
        lowered = text.lower()

        case_id = _extract_case_id(text)
        if any(keyword in lowered for keyword in ["continue", "resume", "继续"]):
            return Intent(
                message=message,
                intent="continue_case",
                parameters={"case_id": case_id} if case_id else {},
            )

        image_dir = _extract_image_dir(text)
        if any(keyword in text for keyword in ["报告", "生成", "病例"]) or "report" in lowered:
            return Intent(
                message=message,
                intent="generate_report",
                case_input=CaseInput(image_dir=image_dir),
                requires_human_confirmation=True,
            )

        return Intent(message=message)

    @staticmethod
    def _fallback_reply(message: str) -> str:
        text = message.strip()
        if "谁" in text or "你是" in text:
            return "我是 ThyroidXAgent，一个甲状腺超声报告生成工作流助手。"
        if any(word in text for word in ["你好", "您好", "hello", "hi"]):
            return "你好，我是 ThyroidXAgent。你可以和我对话，也可以让我根据病例图像生成甲状腺超声报告。"
        return "我可以进行普通对话，也可以帮你生成甲状腺超声报告。请提供病例图片目录后，我会创建病例并等待你确认执行计划。"

    @staticmethod
    def _fallback_agent_action(message: str, context: dict[str, Any]) -> AgentAction:
        text = message.strip()
        lowered = text.lower()
        case = context.get("active_case") or {}
        has_input = bool(context.get("selected_file_count") or case.get("input_count"))
        has_video = bool(context.get("selected_video_count"))

        def fallback(**kwargs: Any) -> AgentAction:
            return AgentAction(decision_source="fallback", **kwargs)

        perception_keywords = [
            "切面", "区域", "结节候选", "roi", "预处理", "分析图像", "分析图片",
            "cdfi", "血流", "彩色多普勒", "像素内容",
        ]
        nodule_analysis_keywords = [
            "详细特征", "结节特征", "成分", "回声", "边缘", "边界", "形态", "钙化",
            "强回声灶", "纵横比", "良恶性", "恶性概率", "tirads", "ti-rads", "分割结节",
            "结节大小", "测量结节", "nodule feature", "characterize", "segmentation",
        ]
        report_requested = "report" in lowered or any(
            keyword in text for keyword in ["报告", "诊断流程", "工作流"]
        )
        video_conversion_requested = any(
            keyword in lowered
            for keyword in ["关键帧", "抽帧", "视频转", "处理视频", "分析视频", "video frame", "keyframe"]
        )
        perception_requested = any(keyword in lowered for keyword in perception_keywords)
        nodule_analysis_requested = any(keyword in lowered for keyword in nodule_analysis_keywords)
        if has_video and (report_requested or video_conversion_requested or perception_requested or nodule_analysis_requested):
            return fallback(
                type="prepare_video_inputs",
                reason_summary="The uploaded ultrasound video must be converted into region-diverse image inputs.",
                requires_confirmation=report_requested,
                proposed_workflow="thyroid-report-generation" if report_requested else None,
            )
        if nodule_analysis_requested:
            return fallback(
                type="analyze_nodule",
                reason_summary="The request needs focused diagnostic tools for a detected nodule candidate.",
                target_image_ids=_extract_requested_image_ids(text),
            )
        if perception_requested:
            return fallback(
                type="inspect_images",
                reason_summary="The request needs observable image priors from the existing preprocessing tool.",
            )

        if any(keyword in text for keyword in ["证据", "依据", "溯源", "为什么这样诊断"]):
            return fallback(
                type="inspect_evidence" if case else "inspect_context",
                reason_summary="The user is asking about evidence associated with the active case.",
            )
        if any(keyword in text for keyword in ["总结报告", "报告总结", "报告内容", "报告说了什么"]):
            return fallback(
                type="summarize_report" if case.get("report_available") else "inspect_context",
                reason_summary="The user is asking about the report associated with the active case.",
            )
        if any(keyword in text for keyword in [
            "上传", "文件", "图片", "图像", "上面的内容", "当前病例", "看到",
            "尺寸", "分辨率", "格式", "损坏", "重复",
        ]):
            if any(keyword in text for keyword in ["生成报告", "生成甲状腺", "跑报告", "开始报告"]):
                return fallback(
                    type="offer_report_workflow",
                    reason_summary="The request asks for a report and suitable image input is available." if has_input else "The request asks for a report but image input is still required.",
                    requires_confirmation=True,
                    proposed_workflow="thyroid-report-generation",
                )
            return fallback(
                type="inspect_context",
                reason_summary="The request depends on the files or case currently visible in this session.",
            )
        if report_requested:
            return fallback(
                type="offer_report_workflow",
                reason_summary="The request asks for a report and suitable image input is available." if has_input else "The request asks for a report but image input is still required.",
                requires_confirmation=True,
                proposed_workflow="thyroid-report-generation",
            )
        if not text:
            return fallback(
                type="ask_clarification",
                reason_summary="The request is empty and needs clarification.",
            )
        return fallback()

    @staticmethod
    def _fallback_agent_response(
        message: str,
        history: list[dict[str, Any]],
        context: dict[str, Any],
        action: AgentAction,
        action_result: dict[str, Any],
    ) -> str:
        selected_files = context.get("selected_files") or []
        case = context.get("active_case") or {}
        if action.type == "inspect_context":
            parts: list[str] = []
            if selected_files:
                names = "、".join(str(item.get("name")) for item in selected_files[:6])
                suffix = "等" if len(selected_files) > 6 else ""
                image_count = sum(1 for item in selected_files if item.get("image_valid") is True)
                video_count = sum(1 for item in selected_files if item.get("video_valid") is True)
                media_parts = []
                if image_count:
                    media_parts.append(f"{image_count} 张图像")
                if video_count:
                    media_parts.append(f"{video_count} 个视频")
                media_text = "、".join(media_parts) or f"{len(selected_files)} 个文件"
                parts.append(f"我能看到当前会话选择了 {media_text}：{names}{suffix}")
                valid = [item for item in selected_files if item.get("image_valid") is True]
                invalid = [item for item in selected_files if item.get("image_valid") is False]
                dimensions = [
                    f"{item.get('name')} {item.get('width')}×{item.get('height')} {item.get('format') or ''}".strip()
                    for item in valid[:3]
                    if item.get("width") and item.get("height")
                ]
                if dimensions:
                    parts.append("已读取基础图像元数据：" + "；".join(dimensions))
                if invalid:
                    parts.append(f"其中 {len(invalid)} 个文件无法作为有效图像解码")
            if case:
                parts.append(
                    f"当前病例是 {case.get('case_id')}，状态为 {case.get('status')}，"
                    f"已登记 {case.get('input_count', 0)} 张图像"
                )
            if not parts:
                return "当前会话里还没有可用的图片或病例上下文。你可以先上传图像，或告诉我想完成什么任务。"
            return "；".join(parts) + "。我会根据你的目标决定是读取已有结果、查看证据，还是建议启动报告工作流。"
        if action.type == "inspect_images":
            if not action_result.get("success"):
                if action_result.get("error") == "no_valid_staged_images":
                    return "当前会话中没有可供 L1 感知的有效图像。请重新上传可正常解码的超声图像后再试。"
                return "这次没有完成图像感知。我保留了当前会话和文件上下文，你可以稍后重试，或直接启动受约束的报告工作流。"
            summary = action_result.get("summary") or {}
            regions = summary.get("regions") or []
            region_text = format_region_codes(regions) if regions else "暂未识别到明确区域"
            return (
                f"我已通过现有预处理工具检查 {summary.get('image_count', 0)} 张图像："
                f"区域/切面为 {region_text}，检测到 {summary.get('nodule_candidate_count', 0)} 张结节候选图像，"
                f"其中 {summary.get('cdfi_image_count', 0)} 张为 CDFI/血流图像。"
                "这些是轻量预处理结果，不等同于最终诊断；如需完整报告，我可以再建议启动定版工作流。"
            )
        if action.type == "analyze_nodule":
            analyses = action_result.get("analyses") or []
            if not action_result.get("success") or not analyses:
                if action_result.get("error") == "no_nodule_candidates":
                    return "当前 L1 结果中没有可供进一步分析的结节候选，因此没有启动分割和 TI-RADS 特征工具。"
                return "这次没有完成候选结节的详细分析。当前会话仍保留原始图像和 L1 结果，可以稍后重试。"
            lines = []
            for analysis in analyses:
                image_id = analysis.get("image_id") or "候选图像"
                if not analysis.get("nodule_detected"):
                    lines.append(f"{image_id}：分割模型未确认存在有效结节区域。")
                    continue
                features = analysis.get("features") or {}
                feature_text = "、".join(
                    f"{_feature_name_cn(name)}为{value.get('class_name_cn') or value.get('class_name')}"
                    for name, value in features.items()
                    if isinstance(value, dict) and (value.get("class_name_cn") or value.get("class_name"))
                )
                size = analysis.get("size_mm") or {}
                size_text = (
                    f"，掩码范围约 {size.get('width')}×{size.get('height')} mm"
                    if size.get("width") is not None and size.get("height") is not None
                    else ""
                )
                diagnosis = analysis.get("diagnosis_label") or "未给出"
                probability = analysis.get("probability_malignant")
                probability_text = f"，恶性概率 {float(probability):.1%}" if probability is not None else ""
                tirads = analysis.get("tirads_level")
                tirads_text = f"，分割模型初步 TI-RADS {tirads} 级" if tirads is not None else ""
                lines.append(
                    f"{image_id}：{feature_text or '特征分类结果不足'}{size_text}；"
                    f"初步分类为 {diagnosis}{probability_text}{tirads_text}。"
                )
            return "已执行结节分割、spacing 和 TI-RADS 特征分类。" + " ".join(lines) + "这些是单图工具结果，应结合完整病例和医生审阅。"
        if action.type == "prepare_video_inputs":
            if not action_result.get("success"):
                return "这次没有从上传的视频中得到可用于报告的关键帧。请确认视频可以正常播放，或上传其他超声视频后重试。"
            summary = action_result.get("summary") or {}
            regions = "、".join(str(item) for item in summary.get("regions") or []) or "未标注区域"
            base = (
                f"已将超声视频转换为 {summary.get('selected_frame_count', 0)} 张关键帧，"
                f"覆盖区域 {regions}。这些关键帧已经作为当前会话的图像输入。"
            )
            if action.proposed_workflow == "thyroid-report-generation":
                return base + "接下来可以启动 thyroid-report-generation skill，生成计划并等待你批准后执行完整报告流程。"
            return base
        if action.type == "offer_report_workflow":
            count = int(action_result.get("input_count") or 0)
            if count <= 0:
                return "可以生成甲状腺超声报告，但当前会话还没有可用图像。请先上传病例图像，我再为你准备受约束的报告工作流。"
            return (
                f"可以。当前有 {count} 张图像可作为输入，但报告工作流尚未启动，"
                "也还没有开始预处理或执行 GPU 工具。请点击 Start Report Workflow："
                "系统将先预处理并设计诊断计划，等待你批准后再执行 GPU 工具，"
                "最后生成带证据追踪的可审阅报告。"
            )
        if action.type == "summarize_report":
            report = str(action_result.get("report") or "")
            return report if report else "当前病例还没有已完成的报告。"
        if action.type == "inspect_evidence":
            keys = action_result.get("tool_result_keys") or []
            warnings = action_result.get("warnings") or []
            if not keys:
                return "当前病例还没有可查询的工具证据。"
            return f"当前报告由 {len(keys)} 类工具结果支撑：{'、'.join(keys)}。现有警告 {len(warnings)} 条。"
        if action.type == "ask_clarification":
            return "请告诉我你希望查看当前文件、分析已有病例结果，还是准备生成一份甲状腺超声报告。"
        if "记得" in message and history:
            return f"记得。当前会话中已有 {len(history)} 条历史消息，我会结合这些上下文继续回答。"
        return LLMClient._fallback_reply(message)


def _extract_case_id(text: str) -> str | None:
    match = re.search(r"\bcase[-_A-Za-z0-9]*\b", text, flags=re.IGNORECASE)
    return match.group(0) if match else None


def _extract_image_dir(text: str) -> str | None:
    candidates = re.findall(
        r"(?<!\S)(?:/|\.\/|~\/|[A-Za-z0-9_.-]+/)[^\s，。；;]+",
        text,
    )
    return candidates[-1] if candidates else None


def _extract_requested_image_ids(text: str) -> list[str]:
    matches = re.findall(r"\bimage[_\s-]?(\d+)\b", text, flags=re.IGNORECASE)
    return list(dict.fromkeys(f"image_{value}" for value in matches))


def _feature_name_cn(name: str) -> str:
    return {
        "composition": "成分",
        "echogenicity": "回声",
        "echogenic_foci": "强回声灶",
        "margin": "边缘",
        "shape": "形态",
    }.get(name, name)


def _compact_history(history: list[dict[str, Any]], limit: int = 12) -> list[dict[str, str]]:
    return [
        {"role": str(item.get("role") or "user"), "content": str(item.get("content") or "")[:2000]}
        for item in history[-limit:]
    ]


def _compact_context(context: dict[str, Any]) -> dict[str, Any]:
    case = dict(context.get("active_case") or {})
    if case.get("report"):
        case["report"] = str(case["report"])[:6000]
    if len(case.get("evidence_trace") or []) > 20:
        case["evidence_trace"] = case["evidence_trace"][-20:]
    return {
        "selected_files": [
            {key: value for key, value in item.items() if key != "stored_path"}
            for item in context.get("selected_files") or []
        ],
        "selected_file_count": context.get("selected_file_count", 0),
        "selected_image_count": context.get("selected_image_count", 0),
        "selected_video_count": context.get("selected_video_count", 0),
        "job_count": context.get("job_count", 0),
        "active_job": context.get("active_job"),
        "active_case": case or None,
        "capabilities": context.get("capabilities") or [],
    }
