"""
LLaVA-Med Zero-shot 甲状腺超声报告生成脚本 (USData 版本)

功能：
  1. 加载 new_Thyroid2.json 中的测试集病例
  2. 对每个病例，使用 image_path 中的图像（默认 2 张）
  3. 使用 LLaVA-Med (llava-med-v1.5-mistral-7b) 进行 zero-shot 报告生成
  4. 输出格式与 generated_reports_gpt-4o.json 一致

注意: LLaVA-Med 是英文模型, prompt 使用英文, 模型会输出英文报告.

依赖安装:
    pip install git+https://github.com/microsoft/LLaVA-Med.git

服务器示例:
    CUDA_VISIBLE_DEVICES=4 python run_zeroshot_llavamed_usdata.py \
        --test-set /path/to/new_Thyroid2.json \
        --image-root /path/to/Thyroid_report \
        --model-path /path/to/llava-med-v1.5-mistral-7b \
        --output ./generated_reports_llavamed_zeroshot_usdata.json
"""

import os
import gc
import json
import random
import argparse
import traceback
from functools import lru_cache
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import torch
from PIL import Image
from tqdm import tqdm

@lru_cache(maxsize=1)
def _llava_runtime():
    try:
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token
        from llava.model.builder import load_pretrained_model
    except ImportError as exc:
        raise RuntimeError(
            "LLaVA-Med is not installed. Install its upstream llava package before inference."
        ) from exc
    return (
        load_pretrained_model,
        process_images,
        tokenizer_image_token,
        IMAGE_TOKEN_INDEX,
        DEFAULT_IMAGE_TOKEN,
        conv_templates,
    )


# ======================== Prompt (English — LLaVA-Med is English-only) ========================
SYSTEM_PROMPT = """You are a professional ultrasound physician. Based on the provided thyroid ultrasound images, strictly follow standard ultrasound reporting conventions to generate a complete Findings section.

# Report Generation Requirements

1. **Output ONLY the "Findings" section**. Do NOT include "Impression", "Diagnostic Opinion", or any other headings.
2. **Style requirement**: Follow the language style and sentence patterns of the reference examples below. Descriptions should be concise and professional.
3. **Content coverage**: Thyroid size and morphology, echogenicity, nodule descriptions (if any, including location, size, borders, shape, echogenicity, blood flow, etc.), and cervical lymph node status.
4. **Regarding measurements**: If precise measurements are not available, describe approximate size ranges or use qualitative descriptions.

Reference Examples:
1. The thyroid is normal in size and shape with homogeneous glandular echogenicity. No definite space-occupying lesions are identified. CDFI shows no abnormal blood flow signals within the gland. No obviously enlarged lymph nodes are seen in bilateral cervical regions.
2. The thyroid appears plump. Multiple mildly hypoechoic nodules are seen in the right lobe, the largest located in the upper-mid portion, measuring approximately _2DS_, with clear borders and regular shape. CDFI shows no detectable blood flow signals. The remaining glandular echogenicity is heterogeneous with a slightly reticular pattern. CDFI shows mildly increased blood flow signals within the gland. No obviously enlarged lymph nodes are seen in bilateral cervical regions.
3. The right lobe of the thyroid appears plump, the left lobe is normal in size and shape. Multiple hypoechoic nodules are seen in both lobes. The largest in the left lobe is located at the upper pole, measuring approximately _2DS_, with indistinct borders and irregular shape. CDFI shows detectable blood flow signals. The largest in the right lobe is located in the mid-lower segment, measuring approximately _2DS_, with clear borders and regular shape, with a slightly hyperechoic center. CDFI shows detectable blood flow signals; the remaining glandular echogenicity is coarsened and reduced, heterogeneous, showing a reticular pattern. CDFI shows abundant blood flow signals within the gland. No obviously enlarged lymph nodes are seen in bilateral cervical regions."""

USER_PROMPT = "Based on the provided thyroid ultrasound images, generate the Findings section of the ultrasound report."


def load_llavamed(model_path: str):
    """
    使用 llava 包加载 LLaVA-Med 模型

    Returns:
        tokenizer, model, image_processor, context_len
    """
    load_pretrained_model, *_ = _llava_runtime()
    print(f"\n加载 LLaVA-Med 模型: {model_path}")

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name="llava-med-v1.5-mistral-7b",
        device_map="auto",
    )

    # 设置 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 扩展上下文窗口 (Mistral-7B 原生支持 32K, LLaVA 默认设 2048 太小)
    MAX_CTX = 4096
    model.config.max_position_embeddings = MAX_CTX
    model.config.max_sequence_length = MAX_CTX
    if hasattr(model.config, 'tokenizer_model_max_length'):
        model.config.tokenizer_model_max_length = MAX_CTX
    tokenizer.model_max_length = MAX_CTX
    context_len = MAX_CTX
    print(f"  已扩展上下文窗口至 {MAX_CTX}")

    print(f"  LLaVA-Med 模型加载完成, context_len={context_len}")
    return tokenizer, model, image_processor, context_len


def load_images_by_path(image_root: str, image_paths: List[str], num_images: int = 2) -> List[Image.Image]:
    """根据 image_path 列表，从 image_root 目录加载图像"""
    all_valid = []
    for img_name in image_paths:
        img_path = Path(image_root) / img_name
        if img_path.exists():
            all_valid.append(img_path)

    # 选择指定数量
    selected = all_valid[:num_images]

    images = []
    for img_path in selected:
        try:
            img = Image.open(img_path).convert('RGB')
            images.append(img)
        except Exception as e:
            print(f"  加载图像失败 {img_path}: {e}")
    return images


def generate_report(
    tokenizer,
    model,
    image_processor,
    images: List[Image.Image],
    max_new_tokens: int = 1024,
) -> str:
    """
    使用 LLaVA-Med 生成超声报告

    Args:
        tokenizer: 分词器
        model: LLaVA-Med 模型
        image_processor: 图像处理器
        images: PIL.Image 列表
        max_new_tokens: 最大生成 token 数

    Returns:
        生成的报告文本
    """
    (
        _,
        process_images,
        tokenizer_image_token,
        IMAGE_TOKEN_INDEX,
        DEFAULT_IMAGE_TOKEN,
        conv_templates,
    ) = _llava_runtime()

    # 构建 LLaVA 对话格式 — 每张图一个 <image> token
    image_tokens = "\n".join([DEFAULT_IMAGE_TOKEN for _ in images])
    full_prompt = f"{image_tokens}\n{SYSTEM_PROMPT}\n\n{USER_PROMPT}"

    # 使用 mistral_instruct 对话模板
    conv = conv_templates["mistral_instruct"].copy()
    conv.append_message(conv.roles[0], full_prompt)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    # 处理图像
    image_tensors = process_images(images, image_processor, model.config)
    if isinstance(image_tensors, list):
        image_tensors = [img.to(model.device, dtype=torch.float16) for img in image_tensors]
    else:
        image_tensors = image_tensors.to(model.device, dtype=torch.float16)

    # 分词
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(model.device)

    # 创建 attention_mask
    attention_mask = torch.ones_like(input_ids)

    # 生成
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            images=image_tensors,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )

    # 解码 — LLaVA generate 可能返回含输入或仅新 token
    if output_ids.shape[1] > input_ids.shape[1]:
        response = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
    else:
        response = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Debug
    if not response.strip():
        gen_len = output_ids.shape[1] - input_ids.shape[1]
        print(f"  [DEBUG] input_ids={input_ids.shape[1]}, output_ids={output_ids.shape[1]}, gen_len={gen_len}")
        print(f"  [DEBUG] output token ids: {output_ids[0].tolist()}")

    # ---- 后处理 ----
    response = response.strip()

    # 清理代码块包装
    if response.startswith("```"):
        lines = response.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        response = "\n".join(lines).strip()

    return response.strip()


def main():
    parser = argparse.ArgumentParser(description="LLaVA-Med Zero-shot 甲状腺超声报告生成 (USData)")
    parser.add_argument('--test-set', type=str, required=True,
                        help='new_Thyroid2.json 路径')
    parser.add_argument('--image-root', type=str, required=True,
                        help='Thyroid_report 图像目录')
    parser.add_argument('--model-path', type=str, required=True,
                        help='LLaVA-Med 模型路径')
    parser.add_argument('--output', type=str,
                        default='./generated_reports_llavamed_zeroshot_usdata.json',
                        help='输出 JSON 文件路径')
    parser.add_argument('--max-cases', type=int, default=None,
                        help='最大处理病例数 (调试用)')
    parser.add_argument('--num-images', type=int, default=2,
                        help='每个病例使用的图像数量 (默认 2)')
    parser.add_argument('--max-new-tokens', type=int, default=1024,
                        help='最大生成 token 数')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)

    # 加载测试集
    print(f"加载测试集: {args.test_set}")
    with open(args.test_set, 'r', encoding='utf-8-sig') as f:
        all_data = json.load(f)

    test_data = all_data.get('test', [])
    print(f"  测试集总共 {len(test_data)} 个病例")

    if args.max_cases:
        test_data = test_data[:args.max_cases]
        print(f"  限制处理前 {args.max_cases} 个病例")

    # 加载模型
    tokenizer, model, image_processor, context_len = load_llavamed(args.model_path)

    # 开始生成
    results = []
    skipped = 0
    start_time = datetime.now()

    print(f"\n{'='*70}")
    print(f"开始 Zero-shot 报告生成 (LLaVA-Med, USData)")
    print(f"  每病例图像数: {args.num_images}")
    print(f"  上下文窗口: {context_len}")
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
            # 1. 加载图像
            images = load_images_by_path(args.image_root, image_paths, num_images=args.num_images)
            if not images:
                print(f"  [跳过] 无可用图像: {case_id}")
                skipped += 1
                continue

            # 2. 生成报告
            generated_report = generate_report(
                tokenizer,
                model,
                image_processor,
                images,
                max_new_tokens=args.max_new_tokens,
            )

            # 3. 记录结果
            results.append({
                "report_id": case_id,
                "generated_report": generated_report,
                "ground_truth": gt_report,
                "model": "llavamed-zeroshot"
            })

            # 输出进度
            if idx % 10 == 0 or idx <= 3:
                elapsed = (datetime.now() - start_time).total_seconds()
                avg_time = elapsed / idx
                remaining = avg_time * (len(test_data) - idx)
                print(f"\n[{idx}/{len(test_data)}] uid={case_id}")
                print(f"  图像数: {len(images)}, GT长度: {len(gt_report)}")
                print(f"  生成报告长度: {len(generated_report)}")
                print(f"  生成报告 (前200字): {generated_report[:200]}")
                print(f"  平均耗时: {avg_time:.1f}s/例, 预估剩余: {remaining/60:.1f}min")

        except Exception as e:
            print(f"\n[错误] {case_id}: {str(e)}")
            traceback.print_exc()
            results.append({
                "report_id": case_id,
                "generated_report": f"[ERROR] {str(e)}",
                "ground_truth": gt_report,
                "model": "llavamed-zeroshot"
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
    non_empty = sum(1 for r in results if r['generated_report'] and not r['generated_report'].startswith('[ERROR]'))

    print(f"\n{'='*70}")
    print(f"生成完成!")
    print(f"  成功: {successful}/{len(results)}")
    print(f"  非空报告: {non_empty}/{len(results)}")
    print(f"  跳过: {skipped}")
    print(f"  总耗时: {total_time/60:.1f} 分钟")
    print(f"  输出文件: {output_path}")
    print(f"{'='*70}")

    # 释放模型
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
