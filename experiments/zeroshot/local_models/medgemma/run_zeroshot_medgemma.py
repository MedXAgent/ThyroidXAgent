"""
MedGemma Zero-shot 甲状腺超声报告生成脚本

功能：
  1. 加载 test_set_single.json 中的 400 个测试集病例
  2. 对每个病例，从 Images/ 中随机选择 5 张图像（不足 5 张则全选）
  3. 使用 MedGemma (image-text-to-text) 模型进行 zero-shot 报告生成
  4. 输出格式与 generated_reports_gpt-4o.json 一致

Usage:
    python run_zeroshot_medgemma.py \
        --test-set /path/to/test_set_single.json \
        --data-root /path/to/ReportData_ROI \
        --model-path /path/to/medgemma-model \
        --output /path/to/output.json \
        --max-cases 400

服务器示例:
    python run_zeroshot_medgemma.py \
        --test-set /path/to/ReportData_ROI/test_set_single.json \
        --data-root /path/to/ReportData_ROI \
        --model-path /path/to/medgemma-1.5-4b-it \
        --output ./generated_reports_medgemma_zeroshot.json
"""

import os
import gc
import json
import glob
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


def get_random_images(images_dir: str, num_images: int = 5) -> List[Image.Image]:
    """从图像目录随机选择指定数量的图像"""
    if not images_dir or not Path(images_dir).exists():
        return []

    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(glob.glob(str(Path(images_dir) / ext)))

    if not image_files:
        return []

    # 随机选择: 不足 num_images 则全选
    selected_files = random.sample(image_files, min(num_images, len(image_files)))

    images = []
    for img_path in selected_files:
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
    user_prompt = "请根据提供的甲状腺超声图像，生成包含超声所见和超声提示的完整超声报告。"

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


def load_ground_truth(case_dir: Path) -> str:
    """加载 ground truth 报告 (findings 部分)"""
    report_path = case_dir / "report.json"
    if not report_path.exists():
        return ""
    try:
        with open(report_path, 'r', encoding='utf-8') as f:
            report_data = json.load(f)
        # report.json 使用 "findings" 字段
        return report_data.get('findings', report_data.get('finding', ''))
    except Exception as e:
        print(f"  加载 GT 失败 {report_path}: {e}")
        return ""


def main():
    parser = argparse.ArgumentParser(description="MedGemma Zero-shot 甲状腺超声报告生成")
    parser.add_argument('--test-set', type=str, required=True,
                        help='test_set_single.json 路径')
    parser.add_argument('--data-root', type=str, required=True,
                        help='ReportData_ROI 根目录')
    parser.add_argument('--model-path', type=str, required=True,
                        help='MedGemma 模型路径')
    parser.add_argument('--output', type=str,
                        default='./generated_reports_medgemma_zeroshot.json',
                        help='输出 JSON 文件路径')
    parser.add_argument('--max-cases', type=int, default=None,
                        help='最大处理病例数 (调试用)')
    parser.add_argument('--num-images', type=int, default=5,
                        help='每个病例随机选择的图像数量 (默认 5)')
    parser.add_argument('--max-new-tokens', type=int, default=2048,
                        help='最大生成 token 数')
    parser.add_argument('--no-quantization', action='store_true',
                        help='不使用 4-bit 量化')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)

    # 加载测试集
    print(f"加载测试集: {args.test_set}")
    with open(args.test_set, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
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
    print(f"开始 Zero-shot 报告生成")
    print(f"  模型类型: {model_type}")
    print(f"  每病例图像数: {args.num_images}")
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    for idx, item in enumerate(tqdm(test_data, desc="生成报告"), 1):
        rel_path = item.get('rel_path', '')
        case_id = item.get('id', rel_path.replace('/', '_'))

        if not rel_path:
            skipped += 1
            continue

        case_dir = Path(args.data_root) / rel_path
        images_dir = case_dir / "Images"

        if not case_dir.exists():
            print(f"  [跳过] 病例目录不存在: {case_dir}")
            skipped += 1
            continue

        try:
            # 1. 随机选择图像
            images = get_random_images(str(images_dir), num_images=args.num_images)
            if not images:
                print(f"  [跳过] 无可用图像: {case_id}")
                skipped += 1
                continue

            # 2. 加载 ground truth
            gt_report = load_ground_truth(case_dir)

            # 3. 生成报告
            generated_report = generate_report(
                pipe,
                model_type,
                images,
                max_new_tokens=args.max_new_tokens,
            )

            # 4. 记录结果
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
                print(f"\n[{idx}/{len(test_data)}] {case_id}")
                print(f"  图像数: {len(images)}, GT长度: {len(gt_report)}")
                print(f"  生成报告 (前100字): {generated_report[:100]}...")
                print(f"  平均耗时: {avg_time:.1f}s/例, 预估剩余: {remaining/60:.1f}min")

        except Exception as e:
            print(f"\n[错误] {case_id}: {str(e)}")
            traceback.print_exc()
            results.append({
                "report_id": case_id,
                "generated_report": f"[ERROR] {str(e)}",
                "ground_truth": load_ground_truth(case_dir),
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
