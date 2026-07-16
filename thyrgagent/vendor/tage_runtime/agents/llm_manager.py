"""
共享LLM管理器
支持双模式加载:
1. Official GPT-OSS-20B (BF16) - 用于 Planner / Executor
2. Unsloth + LoRA (4-bit) - 用于 Report Generator
"""
import gc
import json
import os
import re
import torch
from typing import Optional, Dict, Any, List, Tuple
from urllib.parse import urlparse


class SharedLLMManager:
    """
    共享LLM管理器 - 单例模式

    支持两种模式:
    - Official: 官方 transformers BF16 加载，用于 Planner/Executor
    - Unsloth: 4-bit 量化 + LoRA，用于 Report Generator
    """

    _instance: Optional['SharedLLMManager'] = None
    _model = None
    _tokenizer = None
    _encoding = None
    _api_client = None
    _current_mode = None  # 'official' or 'unsloth_lora'

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config=None):
        """初始化LLM管理器"""
        if config is not None:
            self.config = config

    def is_loaded(self) -> bool:
        """检查LLM是否已加载"""
        if self._use_openai_compatible_backend():
            return self._api_client is not None
        return self._model is not None

    def get_current_mode(self) -> str:
        """获取当前加载模式"""
        return self._current_mode

    def load(self, force_reload: bool = False):
        """
        加载官方 GPT-OSS-20B 模型 (用于 Planner / Executor)

        Args:
            force_reload: 是否强制重新加载
        """
        if self._use_openai_compatible_backend():
            if self._api_client is not None and self._current_mode == 'openai_compatible' and not force_reload:
                print("[LLM Manager] OpenAI-compatible API 已连接，跳过")
                return
            self._load_openai_compatible()
            return

        if self._model is not None and self._current_mode == 'official' and not force_reload:
            print("[LLM Manager] Official 模型已加载，跳过")
            return

        if self._model is not None:
            self.unload()

        self._load_official()

    def _use_openai_compatible_backend(self) -> bool:
        backend = (
            os.getenv("THYROID_LLM_BACKEND", "")
            or os.getenv("TAGE_LLM_BACKEND", "")
        ).strip().lower()
        return backend in {"openai", "openai_compatible", "api", "remote"}

    def _api_settings(self) -> Dict[str, str]:
        base_url = (
            os.getenv("THYROID_LLM_BASE_URL", "").strip()
            or os.getenv("TAGE_LLM_BASE_URL", "").strip()
            or os.getenv("ONLINE_ROUTER_BASE_URL", "").strip()
            or "http://127.0.0.1:8001/v1"
        )
        api_key = (
            os.getenv("THYROID_LLM_API_KEY", "").strip()
            or os.getenv("TAGE_LLM_API_KEY", "").strip()
            or os.getenv("ONLINE_ROUTER_API_KEY", "").strip()
            or "local-router"
        )
        model_name = (
            os.getenv("THYROID_LLM_MODEL", "").strip()
            or os.getenv("TAGE_LLM_MODEL", "").strip()
            or os.getenv("ONLINE_ROUTER_MODEL", "").strip()
            or getattr(self.config, "LLM_MODEL_NAME", "")
        )
        return {"base_url": base_url, "api_key": api_key, "model_name": model_name}

    @staticmethod
    def _is_local_base_url(base_url: str) -> bool:
        host = urlparse(str(base_url or "")).hostname or ""
        return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}

    def _load_openai_compatible(self):
        """连接共享 OpenAI-compatible LLM 服务，避免在 worker 内二次加载 GPT-OSS。"""
        settings = self._api_settings()
        if not settings["model_name"]:
            raise ValueError("未配置 THYROID_LLM_MODEL/ONLINE_ROUTER_MODEL")

        from openai import OpenAI

        client_kwargs: Dict[str, Any] = {
            "api_key": settings["api_key"],
            "base_url": settings["base_url"].rstrip("/"),
        }
        try:
            import httpx

            if self._is_local_base_url(settings["base_url"]):
                client_kwargs["http_client"] = httpx.Client(trust_env=False)
        except Exception:
            pass

        self._api_client = OpenAI(**client_kwargs)
        self._current_mode = 'openai_compatible'
        print(f"[LLM Manager] 使用 OpenAI-compatible API: {settings['base_url']} model={settings['model_name']}")

    def _load_official(self):
        """使用官方 transformers 加载 GPT-OSS-20B (BF16)"""
        print("[LLM Manager] 加载官方 GPT-OSS-20B 模型 (BF16)...")

        from transformers import AutoModelForCausalLM, AutoTokenizer
        from openai_harmony import HarmonyEncodingName, load_harmony_encoding

        # 加载编码器
        self._encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)

        model_name = self.config.LLM_MODEL_NAME
        print(f"[LLM Manager] 模型路径: {model_name}")

        # 加载分词器
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # 加载模型 (BF16)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self._model.eval()

        self._current_mode = 'official'
        print("[LLM Manager] 官方 GPT-OSS-20B 加载完成")

    def unload(self):
        """卸载模型并释放显存"""
        print(f"[LLM Manager] 卸载模型 (当前模式: {self._current_mode})...")

        if self._current_mode == 'openai_compatible':
            client = self._api_client
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass
            self._api_client = None
            self._current_mode = None
            print("[LLM Manager] OpenAI-compatible API 连接已释放")
            return

        if self._model is not None:
            del self._model
            self._model = None

        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None

        if self._encoding is not None:
            del self._encoding
            self._encoding = None

        self._current_mode = None

        # 清理CUDA缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        print("[LLM Manager] 模型已卸载，显存已释放")

    @staticmethod
    def _content_to_text(content_items: Any) -> str:
        if content_items is None:
            return ""
        if not isinstance(content_items, list):
            content_items = [content_items]
        chunks: List[str] = []
        for item in content_items:
            text = getattr(item, "text", None)
            if text:
                chunks.append(str(text))
                continue
            instructions = getattr(item, "instructions", None)
            if instructions:
                chunks.append(str(instructions))
                continue
            if isinstance(item, str):
                chunks.append(item)
                continue
            rendered = str(item).strip()
            if rendered:
                chunks.append(rendered)
        return "\n".join(chunks).strip()

    def _harmony_messages_to_openai(self, messages: list) -> List[Dict[str, str]]:
        converted: List[Dict[str, str]] = []
        for msg in messages or []:
            author = getattr(msg, "author", None)
            role_obj = getattr(author, "role", None)
            role = getattr(role_obj, "value", None) or str(role_obj or "user").lower()
            role = role.replace("role.", "").lower()
            content = self._content_to_text(getattr(msg, "content", ""))
            channel = getattr(msg, "channel", None)
            recipient = getattr(msg, "recipient", None)
            name = getattr(author, "name", None)

            metadata = []
            if channel:
                metadata.append(f"channel={channel}")
            if recipient:
                metadata.append(f"recipient={recipient}")
            if name:
                metadata.append(f"name={name}")
            if metadata:
                content = f"[{' '.join(metadata)}]\n{content}".strip()

            if not content:
                continue
            if role in {"system", "developer"}:
                api_role = "system"
            elif role == "assistant":
                api_role = "assistant"
            else:
                api_role = "user"
            converted.append({"role": api_role, "content": content})
        return converted

    @staticmethod
    def _serialize_harmony_content_items(content_items: Any) -> List[Dict[str, Any]]:
        if content_items is None:
            return []
        if not isinstance(content_items, list):
            content_items = [content_items]

        serialized: List[Dict[str, Any]] = []
        for item in content_items:
            if hasattr(item, "model_dump"):
                serialized.append(
                    {
                        "type": item.__class__.__name__,
                        "data": item.model_dump(),
                    }
                )
                continue
            text = SharedLLMManager._content_to_text(item)
            if text:
                serialized.append({"type": "text", "text": text})
        return serialized

    def _serialize_harmony_request(self, messages: list) -> Dict[str, Any]:
        serialized_messages: List[Dict[str, Any]] = []
        for msg in messages or []:
            author = getattr(msg, "author", None)
            role_obj = getattr(author, "role", None)
            role = getattr(role_obj, "value", None) or str(role_obj or "user").replace("Role.", "").lower()
            role = str(role).lower()
            item: Dict[str, Any] = {
                "role": role,
                "content": self._serialize_harmony_content_items(getattr(msg, "content", None)),
            }
            name = getattr(author, "name", None)
            channel = getattr(msg, "channel", None)
            recipient = getattr(msg, "recipient", None)
            content_type = getattr(msg, "content_type", None)
            if name:
                item["name"] = str(name)
            if channel:
                item["channel"] = getattr(channel, "value", None) or str(channel).replace("Channel.", "").lower()
            if recipient:
                item["recipient"] = str(recipient)
            if content_type:
                item["content_type"] = getattr(content_type, "value", None) or str(content_type)
            serialized_messages.append(item)
        return {"messages": serialized_messages}

    @staticmethod
    def _strip_json_fences(text: str) -> str:
        raw = str(text or "").strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if len(lines) >= 3:
                raw = "\n".join(lines[1:-1]).strip()
        if "{" in raw and "}" in raw:
            raw = raw[raw.find("{"): raw.rfind("}") + 1]
        return raw

    @staticmethod
    def _parse_harmony_text_response(text: str) -> Dict[str, Any]:
        """Parse text-form Harmony channel blocks returned by non-Harmony APIs."""
        content = str(text or "")
        header_pattern = re.compile(r"\[channel=(?P<channel>\w+)(?:\s+recipient=(?P<recipient>[^\]\s]+))?[^\]]*\]")
        matches = list(header_pattern.finditer(content))

        parsed_messages: List[Dict[str, Any]] = []
        analysis_msgs: List[Dict[str, Any]] = []
        commentary_msgs: List[Dict[str, Any]] = []
        final_msgs: List[Dict[str, Any]] = []
        tool_calls: List[Dict[str, Any]] = []

        for index, match in enumerate(matches):
            next_start = matches[index + 1].start() if index + 1 < len(matches) else len(content)
            block_content = content[match.end():next_start].strip()
            if not block_content:
                continue

            channel = match.group("channel")
            recipient = match.group("recipient")
            msg = {
                "role": "assistant",
                "channel": channel,
                "content": block_content,
                "recipient": recipient,
                "content_type": None,
            }
            parsed_messages.append(msg)

            if channel == "analysis":
                analysis_msgs.append(msg)
            elif channel == "commentary":
                commentary_msgs.append(msg)
            elif channel == "final":
                final_msgs.append(msg)

            if recipient and recipient.startswith("functions."):
                tool_name = recipient.replace("functions.", "", 1)
                try:
                    arguments = json.loads(SharedLLMManager._strip_json_fences(block_content))
                    if not isinstance(arguments, dict):
                        arguments = {}
                except Exception:
                    arguments = {}
                tool_calls.append(
                    {
                        "name": tool_name,
                        "arguments": arguments,
                        "raw_content": block_content,
                    }
                )

        final_content = "\n".join(
            str(msg.get("content") or "").strip()
            for msg in final_msgs
            if str(msg.get("content") or "").strip()
        )
        if not parsed_messages:
            final_content = content.strip()

        return {
            "parsed_messages": parsed_messages,
            "analysis": "\n".join(
                str(msg.get("content") or "").strip()
                for msg in analysis_msgs
                if str(msg.get("content") or "").strip()
            ),
            "commentary": commentary_msgs,
            "final": final_msgs,
            "tool_calls": tool_calls,
            "final_content": final_content,
        }

    def _api_chat_completion(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        return_harmony: bool = False,
    ) -> str:
        if self._api_client is None or self._current_mode != 'openai_compatible':
            self.load()
        if self._api_client is None:
            raise RuntimeError("OpenAI-compatible LLM client is not initialized")
        settings = self._api_settings()
        request_kwargs = {
            "model": settings["model_name"],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if return_harmony:
            request_kwargs["extra_body"] = {"return_harmony": True}
        completion = self._api_client.chat.completions.create(**request_kwargs)
        if not completion.choices:
            return ""
        return str(completion.choices[0].message.content or "").strip()

    def _generate_with_parsing_openai(
        self,
        messages: list,
        max_new_tokens: int,
        temperature: float,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        api_messages = [
            {
                "role": "system",
                "content": (
                    "You are the ReAct controller for a thyroid ultrasound workflow. "
                    "Return JSON only with keys: analysis, tool_calls, final_content. "
                    "tool_calls must be a list of {name, arguments}. "
                    "Use tool_calls when a workflow tool should run; use final_content='EXECUTION_COMPLETE' only when all planned work is complete."
                ),
            }
        ]
        api_messages.extend(self._harmony_messages_to_openai(messages))
        harmony_request = self._serialize_harmony_request(messages)
        if self._api_client is None or self._current_mode != 'openai_compatible':
            self.load()
        if self._api_client is None:
            raise RuntimeError("OpenAI-compatible LLM client is not initialized")
        settings = self._api_settings()
        completion = self._api_client.chat.completions.create(
            model=settings["model_name"],
            temperature=temperature,
            max_tokens=max_new_tokens,
            messages=api_messages,
            extra_body={
                "return_harmony": True,
                "harmony_request": harmony_request,
            },
        )
        content = ""
        if completion.choices:
            content = str(completion.choices[0].message.content or "").strip()
        if verbose:
            print("\n[OpenAI-compatible raw response]")
            print(content[:2000] + "..." if len(content) > 2000 else content)
        if "[channel=" in content:
            payload = self._parse_harmony_text_response(content)
        else:
            try:
                payload = json.loads(self._strip_json_fences(content))
            except Exception:
                payload = self._parse_harmony_text_response(content)

        if isinstance(payload.get("parsed_messages"), list):
            parsed_messages = payload.get("parsed_messages") or []
            analysis_msgs = [m for m in parsed_messages if m.get("channel") == "analysis"]
            commentary_msgs = [m for m in parsed_messages if m.get("channel") == "commentary"]
            final_msgs = [m for m in parsed_messages if m.get("channel") == "final"]
            tool_calls = payload.get("tool_calls") or []
            normalized_tool_calls = []
            for item in tool_calls:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                arguments = item.get("arguments") or {}
                if not isinstance(arguments, dict):
                    arguments = {}
                raw_content = str(item.get("raw_content") or json.dumps(arguments, ensure_ascii=False))
                normalized_tool_calls.append({"name": name, "arguments": arguments, "raw_content": raw_content})
            final_content = str(payload.get("final_content") or "").strip()
            if not final_content and final_msgs:
                final_content = "\n".join(str(m.get("content") or "").strip() for m in final_msgs if str(m.get("content") or "").strip())
            return {
                'raw_tokens': [],
                'parsed_messages': parsed_messages,
                'analysis': analysis_msgs,
                'commentary': commentary_msgs,
                'final': final_msgs,
                'tool_calls': normalized_tool_calls,
                'final_content': final_content,
            }

        analysis_text = str(payload.get("analysis") or "").strip()
        final_content = str(payload.get("final_content") or "").strip()
        raw_tool_calls = payload.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raw_tool_calls = []

        parsed_messages: List[Dict[str, Any]] = []
        analysis_msgs: List[Dict[str, Any]] = []
        commentary_msgs: List[Dict[str, Any]] = []
        final_msgs: List[Dict[str, Any]] = []
        tool_calls: List[Dict[str, Any]] = []

        if analysis_text:
            msg = {
                "role": "assistant",
                "channel": "analysis",
                "content": analysis_text,
                "recipient": None,
                "content_type": None,
            }
            parsed_messages.append(msg)
            analysis_msgs.append(msg)

        for item in raw_tool_calls:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            arguments = item.get("arguments") or {}
            if not isinstance(arguments, dict):
                arguments = {}
            raw_content = json.dumps(arguments, ensure_ascii=False)
            msg = {
                "role": "assistant",
                "channel": "commentary",
                "content": raw_content,
                "recipient": f"functions.{name}",
                "content_type": None,
            }
            parsed_messages.append(msg)
            commentary_msgs.append(msg)
            tool_calls.append({"name": name, "arguments": arguments, "raw_content": raw_content})

        if final_content:
            msg = {
                "role": "assistant",
                "channel": "final",
                "content": final_content,
                "recipient": None,
                "content_type": None,
            }
            parsed_messages.append(msg)
            final_msgs.append(msg)

        return {
            'raw_tokens': [],
            'parsed_messages': parsed_messages,
            'analysis': analysis_msgs,
            'commentary': commentary_msgs,
            'final': final_msgs,
            'tool_calls': tool_calls,
            'final_content': final_content,
        }

    @property
    def model(self):
        """获取模型实例"""
        if self._model is None:
            raise RuntimeError("LLM模型未加载，请先调用 load()")
        return self._model

    @property
    def tokenizer(self):
        """获取分词器"""
        if self._tokenizer is None:
            raise RuntimeError("LLM模型未加载，请先调用 load()")
        return self._tokenizer

    @property
    def encoding(self):
        """获取编码器"""
        if self._encoding is None:
            raise RuntimeError("LLM模型未加载，请先调用 load()")
        return self._encoding

    def _generate_tokens(self, messages: list, max_new_tokens: int,
                         temperature: float, top_p: float) -> List[int]:
        """生成token序列"""
        from openai_harmony import Conversation, Role

        conversation = Conversation.from_messages(messages)
        input_ids = self._encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
        input_tensor = torch.tensor([input_ids], device=self._model.device)
        ###2026.4.15 增添###
        attention_mask = torch.ones_like(input_tensor)
        ####################
        with torch.no_grad():
            outputs = self._model.generate(
                input_tensor,
                ###2026.4.15 增添###
                attention_mask=attention_mask,
                ####################
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id
            )

        # 提取新生成的tokens
        new_tokens = outputs[0][len(input_ids):].tolist()

        # 移除停止token
        if new_tokens and new_tokens[-1] == self._tokenizer.eos_token_id:
            new_tokens = new_tokens[:-1]

        return new_tokens

    def _parse_with_streaming(self, tokens: List[int], verbose: bool = False) -> List[Dict[str, Any]]:
        """
        使用StreamableParser解析tokens为结构化消息

        Args:
            tokens: 生成的token列表
            verbose: 是否输出详细信息

        Returns:
            解析后的消息列表，每条消息包含 role, channel, content, recipient, content_type
        """
        from openai_harmony import StreamableParser, Role

        parser = StreamableParser(self._encoding, role=Role.ASSISTANT)

        messages = []
        current_message = {
            "role": None,
            "channel": None,
            "content": "",
            "recipient": None,
            "content_type": None
        }

        for token in tokens:
            parser.process(token)

            # 检测角色或通道变化（新消息开始）
            if (parser.current_role != current_message["role"] or
                parser.current_channel != current_message["channel"]) and current_message["content"]:
                messages.append(current_message.copy())
                current_message = {
                    "role": parser.current_role,
                    "channel": parser.current_channel,
                    "content": parser.last_content_delta or "",
                    "recipient": parser.current_recipient,
                    "content_type": parser.current_content_type
                }
            else:
                # 更新当前消息
                current_message["role"] = parser.current_role
                current_message["channel"] = parser.current_channel
                if parser.last_content_delta:
                    current_message["content"] += parser.last_content_delta
                current_message["recipient"] = parser.current_recipient
                current_message["content_type"] = parser.current_content_type

        # 添加最后一条消息
        if current_message["content"]:
            messages.append(current_message)

        if verbose:
            print(f"\n[LLM解析] 共 {len(messages)} 条消息:")
            for i, msg in enumerate(messages):
                print(f"  [{i}] channel={msg['channel']}, recipient={msg['recipient']}, len={len(msg['content'])}")

        return messages

    def _extract_tool_calls(self, parsed_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """从解析的消息中提取工具调用"""
        tool_calls = []

        for msg in parsed_messages:
            if (msg["channel"] in ["commentary", "analysis"] and
                msg["recipient"] and
                msg["recipient"].startswith("functions.")):

                tool_name = msg["recipient"].replace("functions.", "")
                content = msg["content"].strip()

                try:
                    # 尝试解析JSON参数
                    if content.startswith("{") and content.endswith("}"):
                        arguments = json.loads(content)
                    else:
                        arguments = {}
                except json.JSONDecodeError:
                    arguments = {}

                tool_calls.append({
                    "name": tool_name,
                    "arguments": arguments,
                    "raw_content": content
                })

        return tool_calls

    def generate(self, prompt: str, max_new_tokens: int = 1500,
                 temperature: float = 0.6, top_p: float = 0.6) -> str:
        """
        简单文本生成（不使用Harmony编码）

        Args:
            prompt: 输入提示
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_p: top-p采样参数

        Returns:
            生成的文本
        """
        if self._use_openai_compatible_backend():
            return self._api_chat_completion(
                [{"role": "user", "content": prompt}],
                max_new_tokens,
                temperature,
            )

        if self._model is None:
            self.load()

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id
            )

        response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)

        # 移除输入部分
        if prompt in response:
            response = response[len(prompt):]

        return response.strip()

    def generate_with_harmony(self, messages: list, max_new_tokens: int = 1500,
                              temperature: float = 0.6, top_p: float = 0.6) -> str:
        """
        使用Harmony编码生成文本 (简单模式，不解析通道)

        Args:
            messages: Harmony消息列表
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_p: top-p采样参数

        Returns:
            生成的文本 (原始输出，未分离通道)
        """
        if self._use_openai_compatible_backend():
            return self._api_chat_completion(
                self._harmony_messages_to_openai(messages),
                max_new_tokens,
                temperature,
            )

        if self._model is None:
            self.load()

        new_tokens = self._generate_tokens(messages, max_new_tokens, temperature, top_p)
        response = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

        return response.strip()

    def generate_with_parsing(self, messages: list, max_new_tokens: int = 1500,
                              temperature: float = 0.6, top_p: float = 0.6,
                              verbose: bool = False) -> Dict[str, Any]:
        """
        使用Harmony编码生成并解析通道分离的输出

        这是正确使用openai-harmony的方式，会分离analysis/commentary/final通道

        Args:
            messages: Harmony消息列表
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_p: top-p采样参数
            verbose: 是否输出详细调试信息

        Returns:
            结构化结果字典:
            {
                'raw_tokens': List[int],           # 原始tokens
                'parsed_messages': List[Dict],     # 所有解析后的消息
                'analysis': List[Dict],            # analysis通道消息 (思考过程)
                'commentary': List[Dict],          # commentary通道消息 (工具调用)
                'final': List[Dict],               # final通道消息 (最终输出)
                'tool_calls': List[Dict],          # 提取的工具调用
                'final_content': str               # final通道的合并内容
            }
        """
        if self._use_openai_compatible_backend():
            return self._generate_with_parsing_openai(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                verbose=verbose,
            )

        if self._model is None:
            self.load()

        # 生成tokens
        new_tokens = self._generate_tokens(messages, max_new_tokens, temperature, top_p)

        # 使用StreamableParser解析
        parsed_messages = self._parse_with_streaming(new_tokens, verbose=verbose)

        # 按通道分类
        analysis_msgs = [m for m in parsed_messages if m['channel'] == 'analysis']
        commentary_msgs = [m for m in parsed_messages if m['channel'] == 'commentary']
        final_msgs = [m for m in parsed_messages if m['channel'] == 'final']

        # 提取工具调用
        tool_calls = self._extract_tool_calls(parsed_messages)

        # 合并final通道内容
        final_content = '\n'.join([m['content'].strip() for m in final_msgs if m['content'].strip()])

        if verbose:
            print(f"\n[LLM通道分析]")
            print(f"  analysis消息: {len(analysis_msgs)} 条")
            print(f"  commentary消息: {len(commentary_msgs)} 条")
            print(f"  final消息: {len(final_msgs)} 条")
            print(f"  工具调用: {len(tool_calls)} 个")

            if analysis_msgs:
                print(f"\n[思考过程 (analysis)]")
                for i, msg in enumerate(analysis_msgs):
                    content = msg['content'][:200] + "..." if len(msg['content']) > 200 else msg['content']
                    print(f"  [{i}] {content}")

        return {
            'raw_tokens': new_tokens,
            'parsed_messages': parsed_messages,
            'analysis': analysis_msgs,
            'commentary': commentary_msgs,
            'final': final_msgs,
            'tool_calls': tool_calls,
            'final_content': final_content
        }


def get_llm_manager(config) -> SharedLLMManager:
    """获取共享的LLM管理器实例"""
    manager = SharedLLMManager(config)
    return manager
