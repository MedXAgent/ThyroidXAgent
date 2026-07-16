"""
结节分割+分类工具 (ThyroidSegment3)
多任务模型：分割 + 良恶性诊断 + TIRADS分级
"""
import os
import sys
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import List, Dict, Any
import importlib.util

from tools.base_tool import BatchTool


class NoduleSegmentTool(BatchTool):
    """结节分割+分类工具 - 批量处理图像进行结节分割和初步诊断"""

    def __init__(self, config):
        """
        初始化结节分割工具

        Args:
            config: ToolConfig配置对象
        """
        super().__init__(
            name="nodule_segment",
            description="对甲状腺超声图像进行结节分割，同时输出良恶性诊断和TIRADS分级"
        )
        self.config = config
        self._model = None
        self._device = None
        self._transform = None

    def _load_model(self):
        """延迟加载多任务分割模型"""
        if self._model is not None:
            return

        print("  [Segment] 加载DINOv3_S_UNet多任务模型...")

        segment_dir = self.config.SEGMENTATION_MODEL_DIR

        # 保存原始状态
        original_sys_path = sys.path.copy()
        original_modules = {}
        for mod_name in ['dino_unet_multitask', 'config']:
            if mod_name in sys.modules:
                original_modules[mod_name] = sys.modules[mod_name]
                del sys.modules[mod_name]

        # 临时修改环境
        sys.path.insert(0, segment_dir)

        try:
            # 使用 importlib 加载模型模块
            model_path = os.path.join(segment_dir, 'dino_unet_multitask.py')
            if not os.path.exists(model_path):
                raise ImportError(f"找不到模型文件: {model_path}")

            spec = importlib.util.spec_from_file_location("dino_unet_multitask", model_path)
            model_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(model_module)

            self._device = 'cuda' if torch.cuda.is_available() else 'cpu'

            # 加载模型 (pretrained=False for inference, use_dilation=True for ThyroidSegment4)
            # ThyroidSegment4 使用 DINOv3_S_UNet_MULTITASK 类
            self._model = model_module.DINOv3_S_UNet_MULTITASK(pretrained=False, use_dilation=True).to(self._device)
            checkpoint = torch.load(
                self.config.SEGMENTATION_CHECKPOINT,
                map_location=self._device,
                weights_only=True
            )
            self._model.load_state_dict(checkpoint, strict=False)
            self._model.eval()

        finally:
            # 恢复原始状态
            sys.path = original_sys_path
            for mod_name, mod in original_modules.items():
                sys.modules[mod_name] = mod

        # 设置预处理
        from torchvision import transforms
        self._transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        print("  [Segment] 多任务模型加载完成")

    def segment_single(self, image_path: str, output_dir: str, image_id: str) -> Dict[str, Any]:
        """
        分割单张图像并进行分类

        Args:
            image_path: 图像路径
            output_dir: 掩码输出目录
            image_id: 图像ID

        Returns:
            包含分割和分类结果的字典
        """
        self._load_model()

        try:
            # 加载图像
            img = Image.open(image_path).convert('RGB')
            original_size = img.size  # (width, height)

            # 预处理
            img_tensor = self._transform(img).unsqueeze(0).to(self._device)

            # 推理 - 三个输出: 分割、良恶性、TIRADS
            with torch.no_grad():
                seg_logits, malignant_logits, tirads_logits = self._model(img_tensor)

                # === 分割结果处理 ===
                pred = seg_logits.squeeze().cpu().numpy()
                pred = 1 / (1 + np.exp(-pred))  # sigmoid
                seg_mask = (pred > 0.5).astype(np.uint8)

                # 调整到原始尺寸
                mask_pil = Image.fromarray(seg_mask * 255)
                mask_original_pil = mask_pil.resize(original_size, Image.BILINEAR)
                mask_array = np.array(mask_original_pil) > 127

                # 计算结节面积
                nodule_area = int(np.sum(mask_array))
                nodule_detected = nodule_area > 100  # 结节面积阈值

                # 保存掩码
                mask_filename = f"mask_{image_id}.png"
                mask_path = os.path.join(output_dir, mask_filename)
                mask_original_pil.save(mask_path)

                # === 良恶性诊断处理 ===
                p_malignant = torch.sigmoid(malignant_logits).item()
                if p_malignant >= 0.5:
                    diagnosis_label = 'malignant'
                    diagnosis_confidence = p_malignant
                else:
                    diagnosis_label = 'benign'
                    diagnosis_confidence = 1.0 - p_malignant

                # === TIRADS分级处理 ===
                tirads_probs = torch.softmax(tirads_logits, dim=1).squeeze().cpu().numpy()
                tirads_pred_idx = int(torch.argmax(tirads_logits, dim=1).item())
                tirads_level = tirads_pred_idx + 1  # 0-4 → 1-5
                tirads_confidence = float(tirads_probs[tirads_pred_idx])

                return {
                    'success': True,
                    'image_id': image_id,
                    'image_path': image_path,
                    'mask_path': mask_path,
                    'nodule_detected': nodule_detected,
                    'nodule_area_pixels': nodule_area,
                    # 新增: 良恶性诊断
                    'diagnosis_label': diagnosis_label,
                    'diagnosis_confidence': round(diagnosis_confidence, 4),
                    'probability_malignant': round(p_malignant, 4),
                    # 新增: TIRADS分级 (1-5)
                    'tirads_level': tirads_level,
                    'tirads_confidence': round(tirads_confidence, 4),
                    'tirads_probabilities': [round(p, 4) for p in tirads_probs.tolist()],
                    'message': f'分割完成 | 面积:{nodule_area}px | {diagnosis_label}({diagnosis_confidence:.2f}) | TIRADS-{tirads_level}'
                }

        except Exception as e:
            return {
                'success': False,
                'image_id': image_id,
                'image_path': image_path,
                'error': str(e)
            }

    def execute_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量执行分割和分类

        Args:
            items: 每个item包含 {'image_path': str, 'image_id': str, 'output_dir': str}

        Returns:
            分割+分类结果列表
        """
        if not items:
            return []

        # 获取输出目录
        output_dir = items[0].get('output_dir', './temp_masks')
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n[结节分割+分类] 开始处理 {len(items)} 张图像...")

        results = []
        nodule_count = 0
        malignant_count = 0

        for i, item in enumerate(items):
            image_path = item['image_path']
            image_id = item.get('image_id', f'image_{i:03d}')

            result = self.segment_single(image_path, output_dir, image_id)
            results.append(result)

            if result['success']:
                if result['nodule_detected']:
                    nodule_count += 1
                    if result['diagnosis_label'] == 'malignant':
                        malignant_count += 1
                    print(f"  [{i+1}/{len(items)}] {image_id}: {result['message']}")
                else:
                    print(f"  [{i+1}/{len(items)}] {image_id}: 未检测到结节")
            else:
                print(f"  [{i+1}/{len(items)}] {image_id}: 失败 - {result.get('error')}")

        # 清理CUDA缓存
        self.cleanup_cuda()

        print(f"\n[结节分割+分类] 完成: {nodule_count}/{len(items)} 检测到结节, {malignant_count} 疑似恶性")

        return results

    def get_tool_description(self) -> Dict[str, Any]:
        """获取工具描述"""
        return {
            'name': self.name,
            'description': self.description,
            'input': {
                'image_path': '待分割的图像路径',
                'image_id': '图像ID',
                'output_dir': '掩码输出目录'
            },
            'output': {
                'mask_path': '分割掩码路径',
                'nodule_detected': '是否检测到结节',
                'nodule_area_pixels': '结节面积(像素)',
                'diagnosis_label': '良恶性诊断 (benign/malignant)',
                'diagnosis_confidence': '诊断置信度',
                'tirads_level': 'TIRADS分级 (1-5)',
                'tirads_confidence': 'TIRADS置信度'
            }
        }


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试结节分割+分类")
    parser.add_argument("--image", required=True, help="图像路径")
    parser.add_argument("--output-dir", default="./test_masks", help="输出目录")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import ToolConfig

    config = ToolConfig.from_json(args.config)
    tool = NoduleSegmentTool(config)

    results = tool.execute_batch([{
        'image_path': args.image,
        'image_id': 'test_001',
        'output_dir': args.output_dir
    }])

    print("\n分割+分类结果:")
    for r in results:
        print(f"  成功: {r['success']}")
        if r['success']:
            print(f"  掩码: {r['mask_path']}")
            print(f"  检测到结节: {r['nodule_detected']}")
            print(f"  诊断: {r['diagnosis_label']} ({r['diagnosis_confidence']:.4f})")
            print(f"  TIRADS: Level {r['tirads_level']} ({r['tirads_confidence']:.4f})")
