"""
MedGemma Zero-shot 甲状腺超声报告生成脚本 (USData 版本)

功能：
  1. 加载 new_Thyroid2.json 中的测试集病例
  2. 对每个病例，使用 image_path 中的所有图像（最多 2 张）
  3. 使用 MedGemma (image-text-to-text) 模型进行 zero-shot 报告生成
  4. 输出格式与 generated_reports_gpt-4o.json 一致

Usage:
    python run_zeroshot_usdata.py \
        --test-set /path/to/new_Thyroid2.json \
        --image-root /path/to/Thyroid_report \
        --model-path /path/to/medgemma-model \
        --output /path/to/output.json

服务器示例:
    python run_zeroshot_usdata.py \
        --test-set /path/to/new_Thyroid2.json \
        --image-root /path/to/Thyroid_report \
        --model-path /path/to/medgemma-1.5-4b-it \
        --output ./generated_reports_medgemma_zeroshot_usdata.json
"""

import os
import gc
import json
import random
import argparse
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import torch
from PIL import Image
from tqdm import tqdm
from transformers import pipeline, BitsAndBytesConfig


# ======================== 系统 Prompt ========================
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


def resolve_model_path(model_path: str) -> str:
    """解析模型路径，自动查找 snapshot 目录"""
    model_path = model_path.rstrip('/')

    # 已经是有效模型目录
    config_path = Path(model_path) / "config.json"
    if config_path.exists():
        return model_path

    # HF 缓存目录结构
    snapshots_dir = Path(model_path) / "snapshots"
    if snapshots_dir.exists():
        snapshots = list(snapshots_dir.iterdir())
        if snapshots:
            snapshot_path = str(snapshots[0])
            print(f"  自动解析 snapshot 路径: {snapshot_path}")
            return snapshot_path

    return model_path


def load_medgemma(model_path: str, use_quantization: bool = True):
    """
    加载 MedGemma 模型

    Returns:
        pipe: HuggingFace pipeline
        model_type: 模型类型字符串 (gemma3/gemma3n/gemma/...)
    """
    model_path = resolve_model_path(model_path)
    print(f"\n加载 MedGemma 模型: {model_path}")

    # 读取 config.json 检测模型类型
    config_path = Path(model_path) / "config.json"
    model_type = "unknown"
    if config_path.exists():
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            model_type = config.get("model_type", "unknown")
            print(f"  检测到模型类型: {model_type}")
        except Exception as e:
            print(f"  无法读取 config.json: {e}")

    model_kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if use_quantization:
        print("  使用 4-bit 量化...")
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)

    # 根据模型类型选择 pipeline
    if model_type in ["gemma3", "gemma3n"]:
        print("  使用 image-text-to-text pipeline (多模态)")
        pipe = pipeline(
            "image-text-to-text",
            model=model_path,
            model_kwargs=model_kwargs
        )
    else:
        print("  使用 text-generation pipeline (纯文本)")
        pipe = pipeline(
            "text-generation",
            model=model_path,
            model_kwargs=model_kwargs
        )

    print("  MedGemma 模型加载完成")
    return pipe, model_type


def load_images_by_path(image_root: str, image_paths: List[str]) -> List[Image.Image]:
    """根据 image_path 列表，从 image_root 目录加载所有可用图像"""
    images = []
    for img_name in image_paths:
        img_path = Path(image_root) / img_name
        if not img_path.exists():
            print(f"  图像不存在: {img_path}")
            continue
        try:
            img = Image.open(img_path).convert('RGB')
            images.append(img)
        except Exception as e:
            print(f"  加载图像失败 {img_path}: {e}")
    return images


def generate_report(
    pipe,
    model_type: str,
    images: List[Image.Image],
    max_new_tokens: int = 2048,
) -> str:
    """
    使用 MedGemma 生成超声报告

    Args:
        pipe: MedGemma pipeline
        model_type: 模型类型
        images: PIL.Image 列表
        max_new_tokens: 最大生成 token 数

    Returns:
        生成的报告文本
    """
    user_prompt = "请根据提供的甲状腺超声图像，生成超声所见部分的内容。"

    if model_type in ["gemma3", "gemma3n"]:
        # 多模态格式
        user_content = [{"type": "text", "text": user_prompt}]
        for img in images:
            user_content.append({"type": "image", "image": img})

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}]
            },
            {
                "role": "user",
                "content": user_content
            }
        ]
        output = pipe(text=messages, max_new_tokens=max_new_tokens, do_sample=False)
    else:
        # 纯文本 fallback (不含图像)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        output = pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)

    response = output[0]["generated_text"][-1]["content"]

    # ---- 后处理 ----
    # 1. 提取 <unused95> 后的 final 内容 (丢弃 thinking)
    if "<unused95>" in response:
        parts = response.split("<unused95>")
        response = parts[-1].strip()

    # 2. 处理 <END> 截断
    if "<END>" in response:
        response = response.split("<END>")[0].strip()

    # 3. 清理代码块包装
    if response.startswith("```"):
        lines = response.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        response = "\n".join(lines).strip()

    # 4. 清理可能的标题前缀
    for prefix in ["超声所见：", "超声所见:", "**超声所见**：", "**超声所见**:"]:
        if response.startswith(prefix):
            response = response[len(prefix):].strip()
            break

    return response.strip()


def main():
    parser = argparse.ArgumentParser(description="MedGemma Zero-shot 甲状腺超声报告生成 (USData)")
    parser.add_argument('--test-set', type=str, required=True,
                        help='new_Thyroid2.json 路径')
    parser.add_argument('--image-root', type=str, required=True,
                        help='Thyroid_report 图像目录')
    parser.add_argument('--model-path', type=str, required=True,
                        help='MedGemma 模型路径')
    parser.add_argument('--output', type=str,
                        default='./generated_reports_medgemma_zeroshot_usdata.json',
                        help='输出 JSON 文件路径')
    parser.add_argument('--max-cases', type=int, default=None,
                        help='最大处理病例数 (调试用)')
    parser.add_argument('--max-new-tokens', type=int, default=2048,
                        help='最大生成 token 数')
    parser.add_argument('--no-quantization', action='store_true',
                        help='不使用 4-bit 量化')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)

    # 加载测试集 (new_Thyroid2.json 格式: {"train": [...], "test": [...], "val": [...]})
    print(f"加载测试集: {args.test_set}")
    with open(args.test_set, 'r', encoding='utf-8-sig') as f:
        all_data = json.load(f)

    # 使用 test 分割
    test_data = all_data.get('test', [])
    print(f"  测试集总共 {len(test_data)} 个病例")

    if args.max_cases:
        test_data = test_data[:args.max_cases]
        print(f"  限制处理前 {args.max_cases} 个病例")

    # 加载模型
    pipe, model_type = load_medgemma(
        args.model_path,
        use_quantization=not args.no_quantization
    )

    # 开始生成
    results = []
    skipped = 0
    start_time = datetime.now()

    print(f"\n{'='*70}")
    print(f"开始 Zero-shot 报告生成 (USData)")
    print(f"  模型类型: {model_type}")
    print(f"  图像目录: {args.image_root}")
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    for idx, item in enumerate(tqdm(test_data, desc="生成报告"), 1):
        uid = item.get('uid', '')
        case_id = str(uid)
        image_paths = item.get('image_path', [])
        gt_report = item.get('finding', '')

        if not uid:
            skipped += 1
            continue

        try:
            # 1. 加载所有可用图像 (最多 2 张)
            images = load_images_by_path(args.image_root, image_paths)
            if not images:
                print(f"  [跳过] 无可用图像: {case_id}")
                skipped += 1
                continue

            # 2. 生成报告
            generated_report = generate_report(
                pipe,
                model_type,
                images,
                max_new_tokens=args.max_new_tokens,
            )

            # 3. 记录结果
            results.append({
                "report_id": case_id,
                "generated_report": generated_report,
                "ground_truth": gt_report,
                "model": "medgemma-zeroshot"
            })

            # 输出进度
            if idx % 10 == 0 or idx <= 3:
                elapsed = (datetime.now() - start_time).total_seconds()
                avg_time = elapsed / idx
                remaining = avg_time * (len(test_data) - idx)
                print(f"\n[{idx}/{len(test_data)}] uid={case_id}")
                print(f"  图像数: {len(images)}, GT长度: {len(gt_report)}")
                print(f"  生成报告 (前100字): {generated_report[:100]}...")
                print(f"  平均耗时: {avg_time:.1f}s/例, 预估剩余: {remaining/60:.1f}min")

        except Exception as e:
            print(f"\n[错误] {case_id}: {str(e)}")
            traceback.print_exc()
            results.append({
                "report_id": case_id,
                "generated_report": f"[ERROR] {str(e)}",
                "ground_truth": gt_report,
                "model": "medgemma-zeroshot"
            })

    # 保存结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 统计
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    successful = sum(1 for r in results if not r['generated_report'].startswith('[ERROR]'))

    print(f"\n{'='*70}")
    print(f"生成完成!")
    print(f"  成功: {successful}/{len(results)}")
    print(f"  跳过: {skipped}")
    print(f"  总耗时: {total_time/60:.1f} 分钟")
    print(f"  输出文件: {output_path}")
    print(f"{'='*70}")

    # 释放模型
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
