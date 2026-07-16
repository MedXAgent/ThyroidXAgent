"""
使用 Poe API (gpt-4o-mini) 将 LLaVA-Med 生成的英文报告翻译为中文

输入: generated_reports_llavamed_zeroshot.json (英文 generated_report)
输出: generated_reports_llavamed_zeroshot_cn.json (中文 generated_report)

用法:
    python translate_reports_to_cn.py
    python translate_reports_to_cn.py --input generated_reports_llavamed_zeroshot_usdata.json --output generated_reports_llavamed_zeroshot_usdata_cn.json
"""

import json
import time
import os
import asyncio
import argparse
from dataclasses import dataclass
from typing import List
from pathlib import Path

import fastapi_poe as fp
from tqdm.asyncio import tqdm as async_tqdm


# ===================== 配置 =====================

@dataclass
class TranslateConfig:
    api_key: str = os.environ.get("POE_API_KEY", "")
    bot_name: str = "GPT-4o-Mini"
    max_retries: int = 3
    max_concurrent: int = 50
    requests_per_minute: int = 400


CONFIG = TranslateConfig()


# ===================== 速率限制 =====================

class RateLimiter:
    def __init__(self, requests_per_minute: int):
        self.rpm = requests_per_minute
        self.tokens = requests_per_minute
        self.last_update = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            now = time.monotonic()
            time_passed = now - self.last_update
            self.tokens = min(self.rpm, self.tokens + time_passed * (self.rpm / 60.0))
            self.last_update = now

            if self.tokens < 1:
                wait_time = (1 - self.tokens) / (self.rpm / 60.0)
                await asyncio.sleep(wait_time)
                self.tokens = 0
            else:
                self.tokens -= 1


# ===================== 翻译 Prompt =====================

TRANSLATE_SYSTEM_PROMPT = """你是一位专业的医学翻译专家，专注于超声医学报告的英中翻译。

请将以下英文甲状腺超声报告翻译为中文。要求：
1. 使用标准的中文超声医学术语，保持专业性。
2. 保留所有测量数据、TI-RADS分级等关键信息不做修改。
3. 翻译风格应符合中文超声报告的书写习惯。
4. "Findings" 翻译为 "超声所见"，"Impression" 翻译为 "超声提示"。
5. 如果原文不是有效的超声报告内容（例如只是描述报告应该包含什么，而没有实际的诊断内容），请按原文含义如实翻译。
6. 仅输出翻译后的中文报告，不要添加任何额外说明。"""


# ===================== 翻译器 =====================

class AsyncReportTranslator:
    def __init__(self, config: TranslateConfig):
        self.config = config
        self.limiter = RateLimiter(config.requests_per_minute)
        self.sem = asyncio.Semaphore(config.max_concurrent)

    async def translate_single(self, item: dict, index: int) -> dict:
        """翻译单个报告"""
        report_id = item.get("report_id", "")
        en_report = item.get("generated_report", "")

        # 空报告或错误报告直接跳过
        if not en_report or en_report.startswith("[ERROR]"):
            return {
                **item,
                "generated_report": en_report,  # 保持原样
                "_index": index,
            }

        messages = [
            fp.ProtocolMessage(role="system", content=TRANSLATE_SYSTEM_PROMPT),
            fp.ProtocolMessage(role="user", content=en_report),
        ]

        for attempt in range(self.config.max_retries):
            try:
                await self.limiter.acquire()

                async with self.sem:
                    response_parts = []
                    async for part in fp.get_bot_response(
                        messages=messages,
                        bot_name=self.config.bot_name,
                        api_key=self.config.api_key,
                    ):
                        response_parts.append(part.text)

                    cn_report = "".join(response_parts).strip()

                    return {
                        **item,
                        "generated_report": cn_report,
                        "_index": index,
                    }

            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    print(f"[翻译失败] {report_id}: {e}")
                    return {
                        **item,
                        "generated_report": f"[TRANSLATE_ERROR] {en_report}",
                        "_index": index,
                    }
                await asyncio.sleep(1 + attempt)


# ===================== 主流程 =====================

async def main():
    parser = argparse.ArgumentParser(description="翻译 LLaVA-Med 英文报告为中文")
    parser.add_argument(
        "--input",
        type=str,
        default="generated_reports_llavamed_zeroshot.json",
        help="输入 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 JSON 文件路径 (默认: 输入文件名_cn.json)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: 输入文件不存在 {input_path}")
        return

    # 默认输出文件名
    if args.output is None:
        output_path = input_path.parent / f"{input_path.stem}_cn{input_path.suffix}"
    else:
        output_path = Path(args.output)

    # 1. 加载数据
    print(f"加载数据: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  共 {len(data)} 条报告")

    # 统计需要翻译的数量
    to_translate = sum(
        1
        for item in data
        if item.get("generated_report", "")
        and not item["generated_report"].startswith("[ERROR]")
    )
    print(f"  需翻译: {to_translate} 条, 跳过: {len(data) - to_translate} 条")

    # 2. 初始化翻译器
    translator = AsyncReportTranslator(CONFIG)

    # 3. 创建任务
    tasks = [translator.translate_single(item, i) for i, item in enumerate(data)]

    results = []

    # 4. 执行并显示进度
    print(f"\n开始翻译 (bot: {CONFIG.bot_name}, 并发: {CONFIG.max_concurrent})...")
    for f_task in async_tqdm(
        asyncio.as_completed(tasks), total=len(tasks), desc="翻译进度"
    ):
        res = await f_task
        results.append(res)

    # 5. 按原始顺序排序
    results.sort(key=lambda x: x.get("_index", 0))

    # 移除临时索引字段
    for r in results:
        r.pop("_index", None)

    # 6. 保存结果
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n翻译完成! 结果: {output_path.absolute()}")

    # 统计
    translated_ok = sum(
        1
        for r in results
        if r.get("generated_report", "")
        and not r["generated_report"].startswith("[ERROR]")
        and not r["generated_report"].startswith("[TRANSLATE_ERROR]")
    )
    print(f"  成功翻译: {translated_ok}/{len(results)}")


if __name__ == "__main__":
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    asyncio.run(main())
