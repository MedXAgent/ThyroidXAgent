"""
Poe zero-shot 甲状腺超声报告生成脚本 (KMVE test set)

支持 GPT-4o、GPT-5、Gemini 2.5 Pro、Qwen3.5 Plus 和
Claude Sonnet 4.6。KMVE 原方法不在自身测试集作为比较模型。
数据格式: new_Thyroid2.json (包含 train/test/val 分割)

发布版只从本文件读取 ``SYSTEM_PROMPT``；运行请用 ``python -m experiments.cli zeroshot-poe``。
"""

import os
import sys

# ===================== 0. 代理配置 =====================
PROXY_URL = os.environ.get("POE_PROXY", "").strip()
print(f"配置代理: {PROXY_URL}")
os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
# ======================================================

import asyncio
import base64
import json
import mimetypes
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional
import fastapi_poe as fp

# ===================== 配置 =====================

API_KEY = os.environ.get("POE_API_KEY", "")
# Input directory containing the JSON file
SCRIPT_DIR = Path(__file__).resolve().parent
REPORT_ROOT = SCRIPT_DIR.parent
INPUT_DIR = Path(os.environ.get("KMVE_DATA_ROOT", REPORT_ROOT / "KMVE" / "测试数据"))
# Directory containing the images
IMAGE_DIR = Path(os.environ.get("KMVE_IMAGE_ROOT", INPUT_DIR / "Thyroid_report"))
# JSON file with case data
DATA_FILE = Path(os.environ.get("KMVE_DATA_FILE", INPUT_DIR / "new_Thyroid2.json"))

OUTPUT_DIR = Path(os.environ.get("ZERO_SHOT_OUTPUT_DIR", REPORT_ROOT / "KMVE"))

MODEL_REGISTRY = {
    "gpt-4o": "GPT-4o",
    "gpt-5": "gpt-5-chat",
    "gemini-2.5-pro": "Gemini-2.5-Pro",
    "qwen3.5-397b-a17b": "qwen3.5-397b-a17b",
    "claude-sonnet-4.6": "Claude-Sonnet-4.6",
}

MODEL_EXTRA_PARAMS: Dict[str, Dict[str, object]] = {
    "gemini-2.5-pro": {"thinking_budget": 0},
    "claude-sonnet-4.6": {"reasoning_effort": "none"},
}

USER_PROMPT = "\u8bf7\u5206\u6790\u56fe\u50cf\u5e76\u751f\u6210\u62a5\u544a\u3002"


def select_models() -> Dict[str, str]:
    raw = os.environ.get("POE_MODELS", "").strip()
    if not raw:
        return dict(MODEL_REGISTRY)
    selected = [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]
    unknown = [item for item in selected if item not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown POE_MODELS: {', '.join(unknown)}")
    return {item: MODEL_REGISTRY[item] for item in selected}


MODELS = select_models()

@dataclass
class Config:
    max_concurrent: int = 20
    requests_per_min: int = 150

# ===================== 系统 Prompt =====================

SYSTEM_PROMPT = """你是一位专业的超声科医生，请严格按照超声检查的描述习惯，根据提供的甲状腺超声图像，生成一份完整的超声所见（Findings）。

# 报告生成要求

1. **仅输出"超声所见"部分的内容**，不要包含"超声提示"、"诊断意见"或任何其他标题。
2. **风格要求**：请参考以下范例的语言风格和句式。描述应简洁、专业。
3. **内容涵盖**：甲状腺大小形态、回声情况、结节描述（如有，包括位置、大小、边界、形态、回声、血流等）、颈部淋巴结情况。
4. **关于测量值**：如果无法准确测量，可描述大小范围或使用定性描述。

参考范例:
1.甲状腺大小形态如常，腺体回声均匀，未见明确占位性病变，CDFI示腺体内未见异常血流信号。双侧颈部未见明显肿大淋巴结。
2.甲状腺形态饱满，右叶可见多发偏低回声结节，大者位于中上部，大小约_2DS_，边界清晰，形态规整，CDFI示未探及血流信号。余腺体内回声不均匀，略呈网格状改变，CDFI示腺体内血流信号稍增多。双颈部未见明显肿大淋巴结。
3.甲状腺右叶形态饱满，左叶大小形态正常，双叶可见多个低回声结节，左叶大者位于上极，大小约_2DS_，边界欠清晰，形态欠规整，CDFI示可探及血流信号，右叶大者位于中下段，大小约_2DS_，边界清晰，形态规整，中心部为偏强回声，CDFI示可探及血流信号；余腺体回声增粗减低，欠均匀，呈网格样改变，CDFI示腺体内血流信号丰富。双侧颈部未见明显肿大淋巴结。"""

# ===================== 核心类 =====================

class RateLimiter:
    def __init__(self, rpm):
        self.rpm = rpm
        self.tokens = rpm
        self.last = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            now = time.monotonic()
            elapsed = now - self.last
            self.tokens = min(self.rpm, self.tokens + elapsed * (self.rpm / 60))
            self.last = now
            if self.tokens < 1:
                await asyncio.sleep((1 - self.tokens) / (self.rpm / 60))
                self.tokens = 0
            else:
                self.tokens -= 1

class ZeroShotRunner:
    def __init__(self, api_key, model_key, bot_name, output_file, extra_params: Optional[Dict[str, object]] = None):
        self.api_key = api_key
        self.model_key = model_key
        self.bot_name = bot_name
        self.output_file = output_file
        self.extra_params = extra_params or {}
        self.results = []
        self.processed_ids = set()
        self.load_existing()

    def load_existing(self):
        if self.output_file.exists():
            try:
                with open(self.output_file, 'r', encoding='utf-8') as f:
                    self.results = json.load(f)
                    self.processed_ids = {str(r['report_id']) for r in self.results}
                print(f"[{self.model_key}] 已加载 {len(self.results)} 条历史结果")
            except Exception as e:
                print(f"Error loading existing results: {e}")
                pass

    def save(self):
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)

    def call_openai_compatible(self, images):
        import openai

        client = openai.OpenAI(
            api_key=self.api_key,
            base_url="https://api.poe.com/v1",
        )
        content = [{"type": "text", "text": USER_PROMPT}]
        for image_path in images:
            mime_type, _ = mimetypes.guess_type(str(image_path))
            if not mime_type or not mime_type.startswith("image/"):
                mime_type = "image/png"
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                }
            )

        request_kwargs = {}
        if self.extra_params:
            request_kwargs["extra_body"] = self.extra_params

        response = client.chat.completions.create(
            model=self.bot_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            stream=False,
            **request_kwargs,
        )
        return response.choices[0].message.content or ""

    async def process_case(self, case_data, limiter, sem):
        report_id = str(case_data.get('uid'))

        if report_id in self.processed_ids:
            return

        # Handle images
        image_filenames = case_data.get('image_path', [])
        images = []
        for img_name in image_filenames:
            img_path = IMAGE_DIR / img_name
            if img_path.exists():
                images.append(img_path)

        if len(images) > 15: images = images[:15]

        if not images:
            return

        # Get GT
        gt_text = case_data.get('finding', '')

        if self.model_key == "claude-sonnet-4.6":
            try:
                await limiter.acquire()
                async with sem:
                    generated_text = await asyncio.to_thread(
                        self.call_openai_compatible,
                        images,
                    )
            except Exception as e:
                print(f"[{self.model_key}] Error {report_id}: {e}")
                return

            if generated_text:
                self.results.append({
                    "report_id": report_id,
                    "generated_report": generated_text,
                    "ground_truth": gt_text,
                    "model": self.model_key
                })
                if len(self.results) % 5 == 0:
                    self.save()
                print(f"[{self.model_key}] Finished {report_id}")
            return

        generated_text = ""

        try:
            await limiter.acquire()
            async with sem:
                # 1. 上传图片
                attachments = []
                for img in images:
                    try:
                        with open(img, "rb") as f:
                            att = await fp.upload_file(f, api_key=self.api_key)
                            attachments.append(att)
                    except Exception as e:
                        print(f"Failed to upload image {img}: {e}")

                if not attachments:
                    print(f"[{self.model_key}] No attachments uploaded for {report_id}")
                    return

                # 2. 推理
                sys_msg = fp.ProtocolMessage(role="system", content=SYSTEM_PROMPT)
                user_msg = fp.ProtocolMessage(
                    role="user",
                    content="请分析图像并生成报告。",
                    attachments=attachments
                )

                import fastapi_poe.client as poe_client

                request_kwargs = {}
                if self.extra_params:
                    request_kwargs["extra_params"] = self.extra_params
                request = fp.QueryRequest(
                    query=[sys_msg, user_msg],
                    user_id="",
                    conversation_id="",
                    message_id="",
                    version=poe_client.PROTOCOL_VERSION,
                    type="query",
                    **request_kwargs,
                )

                resp_parts = []
                async for partial in fp.stream_request(
                    request=request,
                    bot_name=self.bot_name,
                    api_key=self.api_key,
                ):
                    resp_parts.append(partial.text)

                generated_text = "".join(resp_parts)

        except Exception as e:
            print(f"[{self.model_key}] Error {report_id}: {e}")
            return

        if generated_text:
            self.results.append({
                "report_id": report_id,
                "generated_report": generated_text,
                "ground_truth": gt_text,
                "model": self.model_key
            })
            # 每5条保存一次
            if len(self.results) % 5 == 0:
                self.save()
            print(f"[{self.model_key}] Finished {report_id}")

async def run_model(model_key, bot_name, all_cases):
    out_file = OUTPUT_DIR / f"generated_reports_{model_key}.json"
    runner = ZeroShotRunner(API_KEY, model_key, bot_name, out_file, extra_params=MODEL_EXTRA_PARAMS.get(model_key))

    limiter = RateLimiter(Config.requests_per_min)
    sem = asyncio.Semaphore(Config.max_concurrent)

    tasks = [runner.process_case(c, limiter, sem) for c in all_cases]
    await asyncio.gather(*tasks)
    runner.save()
    print(f"[{model_key}] 完成！")

async def main():
    if not API_KEY:
        raise RuntimeError("POE_API_KEY is not set")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {DATA_FILE}...")
    try:
        with open(DATA_FILE, 'r', encoding='utf-8-sig') as f:
            cases = json.load(f)
    except Exception as e:
        print(f"Error loading JSON data: {e}")
        return

    print(f"Total keys in JSON: {list(cases.keys())}")

    target_cases = cases.get('test', [])
    print(f"Target Cases (test split): {len(target_cases)}")

    if not target_cases:
        print("Warning: 'test' split not found or empty.")
        return

    for m_key, m_bot in MODELS.items():
        await run_model(m_key, m_bot, target_cases)

if __name__ == "__main__":
    asyncio.run(main())
