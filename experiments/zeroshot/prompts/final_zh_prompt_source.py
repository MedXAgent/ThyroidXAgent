"""
Qwen3.5 zero-shot thyroid ultrasound report generation for SMU-HMC.

The source is retained to preserve the prompt used through the Poe API.
Each case in the SMU-HMC test set contains an Images/ directory.

The release reads only ``SYSTEM_PROMPT`` from this file; run ``python -m experiments.cli zeroshot-poe``.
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
import glob
import mimetypes
import random
import time
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
import fastapi_poe as fp

# ===================== 配置 =====================

API_KEY = os.environ.get("POE_API_KEY", "")
SCRIPT_DIR = Path(__file__).resolve().parent
REPORT_ROOT = SCRIPT_DIR.parent
DATA_ROOT = Path(os.environ.get("SMU_HMC_DATA_ROOT", REPORT_ROOT / "SMU-HMC"))
TEST_SET_FILE = DATA_ROOT / "test_set_single.json"
OUTPUT_DIR = REPORT_ROOT / "SMU-HMC"

MODEL_REGISTRY = {
    "qwen3.5-397b-a17b": "qwen3.5-397b-a17b",
    "claude-sonnet-4.6": "Claude-Sonnet-4.6",
}

MODEL_EXTRA_PARAMS: Dict[str, Dict[str, object]] = {
    "claude-sonnet-4.6": {"reasoning_effort": "none"},
}

NUM_IMAGES = 5  # 每个病例随机选择的图像数量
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

SEED = 42

@dataclass
class Config:
    max_concurrent: int = 20
    requests_per_min: int = 150

# ===================== 系统 Prompt =====================

SYSTEM_PROMPT = """你是一位专业的超声科医生，请严格按照超声检查的描述习惯，根据提供的甲状腺超声图像，生成一份完整的超声报告。

# 报告生成要求

当完成必要的分析后，请基于提取的信息生成一份分段式、结构化的超声所见描述。

**结构与内容要求（请严格按以下分段输出，每段为一段连续文字）：**

**第一段：测量数据**
- 格式：甲状腺左叶大小，右叶大小，峡部厚。
- 说明：若无具体三维数据，可仅描述厚度；若为术后缺如，可省略相应侧测量描述。

**第二段：腺体整体背景**
- 描述甲状腺整体形态、包膜情况、实质回声及背景血流。
- 严禁使用"背景："等标题，直接描述，例如："甲状腺形态大小正常，腺包膜光滑..."。

**第三段：左叶局灶性病变（结节）描述**
- **句式要求**：必须以"甲状腺左叶探及..."或"左叶见..."开头，形成完整的叙述句。
- **多结节处理**：若有多个结节，请使用分号（；）或"另见"、"另于..."连接，**严禁换行或使用列表符号**。
- **内容顺序**：回声性质 + 大小 + 边界 + 形态 + 纵横比（可选）+ 内部特征 + CDFI。
- **示例**：甲状腺左叶探及实性低回声...，CDFI：...；另见无回声...。
- **若无结节**：此段可省略，或并入背景描述中。

**第四段：右叶局灶性病变（结节）描述**
- **句式要求**：必须以"甲状腺右叶探及..."或"右叶见..."开头。
- **格式要求**：同左叶，保持段落连续性，**严禁换行或使用列表符号**。

**第五段：峡部局灶性病变（如有）**
- 格式同上。

**最后一段：颈部淋巴结**
- 描述双侧颈动脉周围或颈部淋巴结情况。


参考范例风格:
范例1:
超声所见：
甲状腺左叶大小约48×18×14mm，右叶大小约60×29×31mm，峡部厚约2mm。
甲状腺左叶及峡部形态未见明显异常，甲状腺右叶体积增大，包膜尚光滑。
甲状腺左叶及峡部实质回声均匀，未见明显异常回声，CDFI：其内可见少量纤细分枝状彩色血流信号。
甲状腺右叶见实性为主的混合性回声，大小约52×30mm，边界可见，似由多个融合而成，内部回声不均匀，内可见细小无回声区，CDFI：其内可见血流信号。
双侧颈部未见明显异常淋巴结回声。
超声提示：
甲状腺右叶肿大并其内混合性回声，符合TI-RADS 3级；
甲状腺左叶及峡部未见明显异常回声。

范例2:
超声所见:
甲状腺左叶大小:47×18.5×16.5mm，右叶大小:45×18×17mm，峡部厚5.5mm。
甲状腺形态大小正常，包膜光滑，腺实质回声不均匀，内可探及多发砂粒状强回声，CDFI：腺体内可见纤细分枝状彩色血流信号。
甲状腺峡部可探及结节回声，大小约16.7×8.2mm、4×3.8mm，边界欠清，较大者形态欠规则，内部回声不均匀，以低回声为主，内可探及多发砂粒状强回声，后方伴声衰减，CDFI：周边及内部均可探及点条状血流信号。
双侧甲状腺内另可探及结节回声，左侧大小约11.7×11.2mm（上极，纵横比大于1）、4.6×4.3mm，右侧大小约8.3×7.2mm（中部）、6.8×5.2mm、5.8×5.3mm等，上述结节边界可见，部分形态欠规则，内部回声不均匀，部分呈中等回声，部分呈低回声，周边及内部均可探及强回声，部分呈斑片状后伴声影，部分呈砂粒状，CDFI：结节周边及内部均可探及点条状血流信号。
双侧颈根部Ⅵ区可探及实质性低回声光团，右侧大小约14×10.6mm、7.6×5.8mm、7.4×6.7mm，左侧大小约14×10.8mm、6.8×3.7mm，上述光团边界可见，形态饱满，内部回声不均匀，较大者内部可探及点状及斑片状强回声，CDFI：周边及内部均可探及点条状血流信号。
左侧颈下部Ⅳ区见实质性低回声光团，大小约35.8×10mm，边界可见，形态饱满，似由数个光团融合而成，内部回声不均匀，内可探及砂粒状强回声，CDFI：周边及内部均可探及丰富点条状血流信号。
超声提示:
甲状腺回声不均伴多发微小钙化，请结合临床；
甲状腺峡部结节伴微小钙化，符合TI-RADS 4c-5级；
双侧甲状腺结节伴钙化，符合TI-RADS 4级；
双侧颈根部Ⅵ区及左侧颈下部Ⅳ区实质性光团伴钙化，考虑肿大淋巴结，转移性可能性大。

范例3:
超声所见:
甲状腺右叶大小:56×22×21mm，左叶大小:52×21×17mm，峡部厚1.8mm。
甲状腺形态大小正常，腺包膜光滑，腺实质回声不均匀，CDFI：内见少量纤细分枝状彩色血流信号。
甲状腺右叶内探及实性等回声，大小约20×15mm，边界清，CDFI：其内可探及血流信号。
甲状腺右叶内另探及混合性回声，大小约13×11mm，边界清，CDFI：其内未探及血流信号。
甲状腺左叶内探及无回声，大小约2.2×1.6mm、2.4×1.5mm，边界清，CDFI：其内未见血流信号。
超声提示:
甲状腺右叶实性及混合性回声，符合TI-RADS 3级，考虑结节性甲状腺肿；

注意:你的回答必须仅包含*超声所见*以及*超声提示*两部分，不能输出任何除此之外与报告诊断无关的内容。"""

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


def get_random_images(images_dir: Path, num_images: int = 5) -> List[Path]:
    """从图像目录随机选择指定数量的图像路径"""
    if not images_dir.exists():
        return []

    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(list(images_dir.glob(ext)))

    if not image_files:
        return []

    return random.sample(image_files, min(num_images, len(image_files)))


def load_ground_truth(case_dir: Path) -> str:
    """加载 ground truth 报告 (findings + hints)"""
    report_path = case_dir / "report.json"
    if not report_path.exists():
        return ""
    try:
        with open(report_path, 'r', encoding='utf-8') as f:
            report_data = json.load(f)
        findings = report_data.get('findings', report_data.get('finding', ''))
        hints = report_data.get('hints', '')
        gt_text = f"超声所见：\n{findings}"
        if hints:
            gt_text += f"\n超声提示：\n{hints}"
        return gt_text
    except Exception as e:
        print(f"  加载 GT 失败 {report_path}: {e}")
        return ""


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
                    self.processed_ids = {r['report_id'] for r in self.results}
                print(f"[{self.model_key}] 已加载 {len(self.results)} 条历史结果")
            except:
                pass

    def save(self):
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)

    def call_openai_compatible(self, images: List[Path]) -> str:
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

    async def process_case(self, item, limiter, sem):
        rel_path = item.get('rel_path', '')
        case_id = item.get('id', rel_path.replace('/', '_'))

        if case_id in self.processed_ids:
            return
        if not rel_path:
            return

        case_dir = DATA_ROOT / rel_path
        images_dir = case_dir / "Images"

        if not case_dir.exists():
            return

        # 随机选择图像
        images = get_random_images(images_dir, num_images=NUM_IMAGES)
        if not images:
            return

        # 获取 GT
        gt_text = load_ground_truth(case_dir)

        if self.model_key == "claude-sonnet-4.6":
            try:
                await limiter.acquire()
                async with sem:
                    generated_text = await asyncio.to_thread(
                        self.call_openai_compatible,
                        images,
                    )
            except Exception as e:
                print(f"[{self.model_key}] Error {case_id}: {e}")
                return

            if generated_text:
                self.results.append({
                    "report_id": case_id,
                    "generated_report": generated_text,
                    "ground_truth": gt_text,
                    "model": self.model_key
                })
                if len(self.results) % 5 == 0:
                    self.save()
                print(f"[{self.model_key}] Finished {case_id}")
            return

        generated_text = ""

        try:
            await limiter.acquire()
            async with sem:
                # 1. 上传图片
                attachments = []
                for img in images:
                    with open(img, "rb") as f:
                        att = await fp.upload_file(f, api_key=self.api_key)
                        attachments.append(att)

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
            print(f"[{self.model_key}] Error {case_id}: {e}")
            return

        if generated_text:
            self.results.append({
                "report_id": case_id,
                "generated_report": generated_text,
                "ground_truth": gt_text,
                "model": self.model_key
            })
            # 每5条保存一次
            if len(self.results) % 5 == 0:
                self.save()
            print(f"[{self.model_key}] Finished {case_id}")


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
    random.seed(SEED)

    # 加载测试集
    print(f"加载测试集: {TEST_SET_FILE}")
    with open(TEST_SET_FILE, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"  测试集总共 {len(test_data)} 个病例")

    for m_key, m_bot in MODELS.items():
        await run_model(m_key, m_bot, test_data)


if __name__ == "__main__":
    asyncio.run(main())
