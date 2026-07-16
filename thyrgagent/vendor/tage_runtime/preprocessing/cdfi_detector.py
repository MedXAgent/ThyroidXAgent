"""
CDFI模态检测工具
区分原始模态图像(Original)和CDFI血流模态图像
修复: uint8溢出问题 + 可选饱和度过滤
"""
import os
import sys
import cv2
import numpy as np
from typing import List, Dict, Any, Union
from PIL import Image


class CDFIDetector:
    """CDFI模态检测器 - 使用RGB血流检测区分图像模态"""

    def __init__(self, config):
        """
        初始化CDFI检测器

        Args:
            config: ToolConfig配置对象
        """
        self.config = config
        self._predictor = None

        # RGB检测参数
        self.rgb_threshold = 40
        self.min_flow_ratio = 0.001
        self.sat_thresh = 30  # HSV饱和度过滤阈值,0表示关闭

    def _load_predictor(self):
        """延迟加载CDFI预测器"""
        if self._predictor is None:
            print("  [CDFI] 加载CDFI检测模型...")

            if self.config.CDFI_TOOL_DIR not in sys.path:
                sys.path.insert(0, self.config.CDFI_TOOL_DIR)

            from cdfi_predictor_enhanced import CDFIPredictorEnhanced

            self._predictor = CDFIPredictorEnhanced(
                prototypes_path=self.config.CDFI_PROTOTYPES,
                rgb_threshold=self.rgb_threshold,
                min_flow_ratio=self.min_flow_ratio
            )
            print("  [CDFI] CDFI检测模型加载完成")

    def detect_modal_simple(self, image: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        使用简单的RGB检测判断是否为CDFI图像
        不加载完整模型，仅使用RGB颜色分析

        修复:
        1. uint8溢出问题 - 转为int16再做加法
        2. 饱和度过滤 - 抑制灰阶噪声

        Args:
            image: 图像路径或numpy数组

        Returns:
            检测结果字典
        """
        # 读取图像
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                return {'success': False, 'error': f'无法读取图像: {image}'}
        else:
            img = image

        h, w = img.shape[:2]

        # 裁剪上下边缘(去除可能的UI区域)
        crop_top = int(0.1 * h)
        crop_bottom = int(0.9 * h)
        roi = img[crop_top:crop_bottom, :]

        # 提取BGR通道 - 关键修复: 转成更大整型，避免uint8溢出
        b, g, r = cv2.split(roi)
        b = b.astype(np.int16)
        g = g.astype(np.int16)
        r = r.astype(np.int16)

        # 检测红色和蓝色血流信号
        td = self.rgb_threshold
        red_mask = (r > g + td) & (r > b + td)
        blue_mask = (b > g + td) & (b > r + td)

        # 可选: 饱和度过滤，进一步抑制灰阶噪声
        # CDFI真彩通常饱和度很高，灰阶噪声饱和度很低
        if self.sat_thresh > 0:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            sat_mask = sat > self.sat_thresh
            red_mask = red_mask & sat_mask
            blue_mask = blue_mask & sat_mask

        # 合并掩码
        color_mask = (red_mask | blue_mask).astype(np.uint8) * 255

        # 形态学去噪 - 移除小噪点
        kernel = np.ones((3, 3), np.uint8)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)

        # 计算彩色像素比例
        total_pixels = color_mask.size
        color_pixels = np.sum(color_mask > 0)
        color_ratio = color_pixels / (total_pixels + 1e-8)

        # 判断模态
        is_cdfi = color_ratio >= self.min_flow_ratio

        return {
            'success': True,
            'is_cdfi': is_cdfi,
            'modal': 'cdfi' if is_cdfi else 'original',
            'color_ratio': float(color_ratio),
            'has_red': bool(np.sum(red_mask) > 0),
            'has_blue': bool(np.sum(blue_mask) > 0)
        }

    def detect_single(self, image_path: str, use_full_model: bool = False) -> Dict[str, Any]:
        """
        检测单张图像的模态

        Args:
            image_path: 图像路径
            use_full_model: 是否使用完整模型(包含血流描述)

        Returns:
            检测结果字典
        """
        try:
            if use_full_model:
                self._load_predictor()
                result = self._predictor.predict(image_path)

                return {
                    'success': True,
                    'image_path': image_path,
                    'is_cdfi': result['rgb_detection']['has_flow'],
                    'modal': 'cdfi' if result['rgb_detection']['has_flow'] else 'original',
                    'cdfi_description': result['final_result'] if result['rgb_detection']['has_flow'] else None,
                    'confidence': result['confidence'],
                    'color_ratio': result['rgb_detection']['color_ratio']
                }
            else:
                # 使用简单RGB检测
                result = self.detect_modal_simple(image_path)
                result['image_path'] = image_path
                return result

        except Exception as e:
            return {
                'success': False,
                'image_path': image_path,
                'error': str(e)
            }

    def detect_batch(self, image_paths: List[str], use_full_model: bool = False) -> Dict[str, Dict[str, Any]]:
        """
        批量检测图像模态

        Args:
            image_paths: 图像路径列表
            use_full_model: 是否使用完整模型

        Returns:
            以image_path为key的结果字典
        """
        print(f"\n[CDFI检测] 开始检测 {len(image_paths)} 张图像的模态...")

        results = {}
        cdfi_count = 0
        original_count = 0

        for i, image_path in enumerate(image_paths):
            result = self.detect_single(image_path, use_full_model)
            results[image_path] = result

            if result['success']:
                if result['modal'] == 'cdfi':
                    cdfi_count += 1
                    print(f"  [{i+1}/{len(image_paths)}] {os.path.basename(image_path)}: CDFI (ratio={result['color_ratio']:.4f})")
                else:
                    original_count += 1
                    print(f"  [{i+1}/{len(image_paths)}] {os.path.basename(image_path)}: Original")
            else:
                print(f"  [{i+1}/{len(image_paths)}] {os.path.basename(image_path)}: 失败 - {result.get('error')}")

        print(f"\n[CDFI检测] 完成: {original_count} Original, {cdfi_count} CDFI")

        return results


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试CDFI模态检测")
    parser.add_argument("--image-dir", required=True, help="图像目录")
    parser.add_argument("--full-model", action="store_true", help="使用完整模型")
    args = parser.parse_args()

    # 创建简单配置
    class SimpleConfig:
        CDFI_TOOL_DIR = ""
        CDFI_PROTOTYPES = ""

    config = SimpleConfig()

    # 获取图像列表
    extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = []
    for f in os.listdir(args.image_dir):
        if any(f.lower().endswith(ext) for ext in extensions):
            image_paths.append(os.path.join(args.image_dir, f))

    # 检测
    detector = CDFIDetector(config)
    results = detector.detect_batch(sorted(image_paths), use_full_model=args.full_model)
