"""
ROI预处理工具
从原始图像中提取ROI区域，去除仪器UI部分
"""
import os
import sys
import cv2
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional


class ROIPreprocessor:
    """ROI预处理器 - 批量处理图像提取ROI"""

    def __init__(self, config):
        """
        初始化ROI预处理器

        Args:
            config: ToolConfig配置对象
        """
        self.config = config
        self._extractor = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def _load_extractor(self):
        """延迟加载ROI提取器"""
        if self._extractor is None:
            print("  [ROI] 加载ROI提取模型...")

            # 添加工具目录到路径
            if self.config.ROI_TOOL_DIR not in sys.path:
                sys.path.insert(0, self.config.ROI_TOOL_DIR)

            from roi_extractor import ROIExtractor

            self._extractor = ROIExtractor(
                checkpoint_path=self.config.ROI_MODEL_CHECKPOINT,
                device=self.device,
                img_size=224,
                threshold=0.5
            )
            print("  [ROI] ROI提取模型加载完成")

    def process_single(self, image_path: str, output_dir: str) -> Dict[str, Any]:
        """
        处理单张图像

        Args:
            image_path: 原始图像路径
            output_dir: 输出目录

        Returns:
            处理结果字典
        """
        self._load_extractor()

        try:
            # 提取ROI
            roi = self._extractor.extract_roi(image_path)

            # 保存ROI图像
            image_name = Path(image_path).stem
            roi_filename = f"roi_{image_name}.png"
            roi_path = os.path.join(output_dir, roi_filename)

            # 转换为BGR格式并保存
            roi_bgr = (roi[:, :, ::-1] * 255).astype(np.uint8)
            cv2.imwrite(roi_path, roi_bgr)

            return {
                'success': True,
                'original_path': image_path,
                'roi_path': roi_path,
                'roi_shape': roi.shape,
                'message': f'ROI提取成功: {roi_path}'
            }

        except Exception as e:
            return {
                'success': False,
                'original_path': image_path,
                'roi_path': None,
                'error': str(e)
            }

    def process_batch(self, image_paths: List[str], output_dir: str) -> Dict[str, Dict[str, Any]]:
        """
        批量处理图像

        Args:
            image_paths: 图像路径列表
            output_dir: 输出目录

        Returns:
            以image_id为key的结果字典
        """
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n[ROI预处理] 开始处理 {len(image_paths)} 张图像...")
        results = {}

        for i, image_path in enumerate(image_paths):
            image_id = f"image_{i:03d}"
            print(f"  [{i+1}/{len(image_paths)}] 处理: {os.path.basename(image_path)}")

            result = self.process_single(image_path, output_dir)
            result['image_id'] = image_id
            results[image_id] = result

            if result['success']:
                print(f"    ✓ ROI提取成功")
            else:
                print(f"    ✗ ROI提取失败: {result.get('error', 'Unknown error')}")

        # 清理CUDA缓存
        self._cleanup_cuda()

        success_count = sum(1 for r in results.values() if r['success'])
        print(f"\n[ROI预处理] 完成: {success_count}/{len(image_paths)} 成功")

        return results

    def _cleanup_cuda(self):
        """清理CUDA缓存"""
        import gc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试ROI预处理")
    parser.add_argument("--image-dir", required=True, help="图像目录")
    parser.add_argument("--output-dir", default="./roi_output", help="输出目录")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件")
    args = parser.parse_args()

    # 加载配置
    from config import ToolConfig
    config = ToolConfig.from_json(args.config)

    # 获取图像列表
    extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = []
    for f in os.listdir(args.image_dir):
        if any(f.lower().endswith(ext) for ext in extensions):
            image_paths.append(os.path.join(args.image_dir, f))

    # 处理
    preprocessor = ROIPreprocessor(config)
    results = preprocessor.process_batch(sorted(image_paths), args.output_dir)

    print("\n处理结果:")
    for image_id, result in results.items():
        status = "✓" if result['success'] else "✗"
        print(f"  {status} {image_id}: {result.get('roi_path', result.get('error'))}")
