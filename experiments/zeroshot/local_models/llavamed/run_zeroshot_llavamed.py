"""
LLaVA-Med Zero-shot 甲状腺超声报告生成脚本 (ReportData_ROI 版本)

功能：
  1. 加载 test_set_single.json 中的测试集病例
  2. 对每个病例，从 Images/ 中随机选择图像
  3. 使用 LLaVA-Med (llava-med-v1.5-mistral-7b) 进行 zero-shot 报告生成
  4. 输出格式与 generated_reports_gpt-4o.json 一致

注意: LLaVA-Med 是英文模型, prompt 使用英文, 模型会输出英文报告.

依赖安装:
    pip install git+https://github.com/microsoft/LLaVA-Med.git

服务器示例:
    CUDA_VISIBLE_DEVICES=4 python run_zeroshot_llavamed.py \
        --test-set /path/to/ReportData_ROI/test_set_single.json \
        --data-root /path/to/ReportData_ROI \
        --model-path /path/to/llava-med-v1.5-mistral-7b \
        --output ./generated_reports_llavamed_zeroshot.json
"""

import os
import gc
import json
import glob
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
SYSTEM_PROMPT = """You are a professional ultrasound physician. Based on the provided thyroid ultrasound images, strictly follow standard ultrasound reporting conventions to generate a complete ultrasound report.

# Report Generation Requirements

After completing the necessary analysis, generate a segmented, structured ultrasound findings description based on the extracted information.

**Structure and Content Requirements (strictly output in the following segments, each as a continuous paragraph):**

**Paragraph 1: Measurements**
- Format: Left lobe dimensions, right lobe dimensions, isthmus thickness.
- Note: If no specific 3D measurements are available, describe thickness only; if post-surgical absence, omit the corresponding side.

**Paragraph 2: Overall Gland Background**
- Describe the overall thyroid morphology, capsule condition, parenchymal echogenicity, and background blood flow.
- Do NOT use headings like "Background:". Describe directly, e.g., "The thyroid is normal in size and shape, with a smooth capsule..."

**Paragraph 3: Left Lobe Focal Lesions (Nodules)**
- **Sentence requirement**: Must begin with "A ... was detected in the left lobe of the thyroid" or similar phrasing.
- **Multiple nodules**: Use semicolons or "additionally" to connect descriptions. **No line breaks or bullet points.**
- **Content order**: Echogenicity + size + borders + shape + aspect ratio (optional) + internal features + CDFI.
- **If no nodules**: This paragraph may be omitted or merged with the background description.

**Paragraph 4: Right Lobe Focal Lesions (Nodules)**
- **Sentence requirement**: Must begin with "A ... was detected in the right lobe of the thyroid" or similar.
- **Format**: Same as left lobe, maintain paragraph continuity. **No line breaks or bullet points.**

**Paragraph 5: Isthmus Focal Lesions (if any)**
- Same format as above.

**Final Paragraph: Cervical Lymph Nodes**
- Describe bilateral cervical or peri-carotid lymph node findings.


Reference Examples:
Example 1:
Findings:
The left lobe of the thyroid measures approximately 48×18×14mm, the right lobe approximately 60×29×31mm, and the isthmus is approximately 2mm thick.
The left lobe and isthmus show no obvious morphological abnormalities. The right lobe is enlarged with a relatively smooth capsule.
The parenchymal echogenicity of the left lobe and isthmus is homogeneous with no obvious abnormal echoes. CDFI: sparse branching color flow signals are seen within.
A predominantly solid mixed echogenic mass is seen in the right lobe, measuring approximately 52×30mm, with visible borders, appearing to be formed by fusion of multiple lesions. The internal echogenicity is heterogeneous with small anechoic areas. CDFI: blood flow signals are detected within.
No obviously abnormal lymph node echoes are seen in the bilateral cervical regions.
Impression:
Enlargement of the right thyroid lobe with mixed echogenic mass, consistent with TI-RADS 3;
No obvious abnormal echoes in the left lobe and isthmus.

Example 2:
Findings:
The left lobe measures 47×18.5×16.5mm, the right lobe 45×18×17mm, and the isthmus is 5.5mm thick.
The thyroid is normal in size and shape with a smooth capsule. The parenchymal echogenicity is heterogeneous with multiple punctate hyperechoic foci. CDFI: fine branching color flow signals are seen within the gland.
Nodular echoes are detected in the isthmus, measuring approximately 16.7×8.2mm and 4×3.8mm, with indistinct borders. The larger one is irregular in shape with heterogeneous internal echogenicity, predominantly hypoechoic, containing multiple punctate hyperechoic foci with posterior acoustic attenuation. CDFI: punctate and linear flow signals are detected peripherally and internally.
Additional nodular echoes are detected bilaterally: left side measuring 11.7×11.2mm (upper pole, taller-than-wide) and 4.6×4.3mm; right side measuring 8.3×7.2mm (mid-portion), 6.8×5.2mm, 5.8×5.3mm, etc. These nodules have visible borders, some with irregular shapes, heterogeneous internal echogenicity, some isoechoic, some hypoechoic, with peripheral and internal hyperechoic foci, some plaque-like with posterior shadowing, some punctate. CDFI: punctate and linear flow signals detected peripherally and internally.
Solid hypoechoic masses are detected in bilateral level VI regions: right side measuring 14×10.6mm, 7.6×5.8mm, 7.4×6.7mm; left side 14×10.8mm, 6.8×3.7mm, with visible borders, plump morphology, heterogeneous internal echogenicity. CDFI: punctate and linear flow signals detected peripherally and internally.
A solid hypoechoic mass in the left level IV region, measuring approximately 35.8×10mm, with visible borders, plump shape, appearing to be formed by fusion of several masses, with heterogeneous internal echogenicity containing punctate hyperechoic foci. CDFI: abundant punctate and linear flow signals detected peripherally and internally.
Impression:
Heterogeneous thyroid echogenicity with multiple microcalcifications, correlate clinically;
Isthmus nodules with microcalcifications, consistent with TI-RADS 4c-5;
Bilateral thyroid nodules with calcifications, consistent with TI-RADS 4;
Solid masses with calcifications in bilateral level VI and left level IV, suspicious for metastatic lymph nodes.

Example 3:
Findings:
The right lobe measures 56×22×21mm, the left lobe 52×21×17mm, and the isthmus is 1.8mm thick.
The thyroid is normal in size and shape with a smooth capsule. The parenchymal echogenicity is heterogeneous. CDFI: sparse fine branching color flow signals are seen within.
A solid isoechoic lesion is detected in the right lobe, measuring approximately 20×15mm, with clear borders. CDFI: blood flow signals are detected within.
An additional mixed echogenic lesion is detected in the right lobe, measuring approximately 13×11mm, with clear borders. CDFI: no blood flow signals detected within.
Anechoic lesions are detected in the left lobe, measuring approximately 2.2×1.6mm and 2.4×1.5mm, with clear borders. CDFI: no blood flow signals seen within.
Impression:
Solid and mixed echogenic lesions in the right thyroid lobe, consistent with TI-RADS 3, consider nodular goiter;

Note: Your response must contain ONLY the *Findings* and *Impression* sections. Do not output any content unrelated to the diagnostic report."""

USER_PROMPT = "Based on the provided thyroid ultrasound images, generate a complete ultrasound report including Findings and Impression."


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


def get_random_images(images_dir: str, num_images: int = 2) -> List[Image.Image]:
    """从图像目录随机选择指定数量的图像"""
    if not images_dir or not Path(images_dir).exists():
        return []

    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(glob.glob(str(Path(images_dir) / ext)))

    if not image_files:
        return []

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
    # 先尝试切片, 如果 output 比 input 短则直接解码全部
    if output_ids.shape[1] > input_ids.shape[1]:
        response = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
    else:
        response = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Debug
    gen_len = output_ids.shape[1] - input_ids.shape[1]
    if not response.strip():
        print(f"  [DEBUG] input_ids={input_ids.shape[1]}, output_ids={output_ids.shape[1]}, gen_len={gen_len}")
        # 打印 raw token ids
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


def load_ground_truth(case_dir: Path) -> str:
    """加载 ground truth 报告 (findings 部分)"""
    report_path = case_dir / "report.json"
    if not report_path.exists():
        return ""
    try:
        with open(report_path, 'r', encoding='utf-8') as f:
            report_data = json.load(f)
        return report_data.get('findings', report_data.get('finding', ''))
    except Exception as e:
        print(f"  加载 GT 失败 {report_path}: {e}")
        return ""


def main():
    parser = argparse.ArgumentParser(description="LLaVA-Med Zero-shot 甲状腺超声报告生成")
    parser.add_argument('--test-set', type=str, required=True,
                        help='test_set_single.json 路径')
    parser.add_argument('--data-root', type=str, required=True,
                        help='ReportData_ROI 根目录')
    parser.add_argument('--model-path', type=str, required=True,
                        help='LLaVA-Med 模型路径')
    parser.add_argument('--output', type=str,
                        default='./generated_reports_llavamed_zeroshot.json',
                        help='输出 JSON 文件路径')
    parser.add_argument('--max-cases', type=int, default=None,
                        help='最大处理病例数 (调试用)')
    parser.add_argument('--num-images', type=int, default=2,
                        help='每个病例随机选择的图像数量 (默认 2)')
    parser.add_argument('--max-new-tokens', type=int, default=1024,
                        help='最大生成 token 数')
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
    tokenizer, model, image_processor, context_len = load_llavamed(args.model_path)

    # 开始生成
    results = []
    skipped = 0
    start_time = datetime.now()

    print(f"\n{'='*70}")
    print(f"开始 Zero-shot 报告生成 (LLaVA-Med)")
    print(f"  每病例图像数: {args.num_images}")
    print(f"  上下文窗口: {context_len}")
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
                tokenizer,
                model,
                image_processor,
                images,
                max_new_tokens=args.max_new_tokens,
            )

            # 4. 记录结果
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
                print(f"\n[{idx}/{len(test_data)}] {case_id}")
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
                "ground_truth": load_ground_truth(case_dir),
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
