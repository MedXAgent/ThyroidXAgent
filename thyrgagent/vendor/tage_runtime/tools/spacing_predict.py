"""
Spacing预测工具
预测甲状腺超声图像的像素间距(mm/pixel)
"""
import os
import sys
import torch
from typing import List, Dict, Any

from tools.base_tool import BatchTool


class SpacingPredictTool(BatchTool):
    """Spacing预测工具 - 批量预测图像的像素间距"""

    def __init__(self, config):
        """
        初始化Spacing预测工具

        Args:
            config: ToolConfig配置对象
        """
        super().__init__(
            name="spacing_predict",
            description="预测甲状腺超声图像的像素间距(mm/pixel)，用于计算结节的实际物理尺寸"
        )
        self.config = config
        self._evaluator = None

    def _load_evaluator(self):
        """延迟加载Spacing预测器"""
        if self._evaluator is None:
            print("  [Spacing] 加载Spacing预测模型...")

            # 保存原始 sys.path，避免与其他模块的 evaluate.py 冲突
            original_path = sys.path.copy()

            # 临时将 SPACING_TOOL_DIR 放到最前面
            # 并移除可能包含其他 evaluate.py 的目录
            spacing_dir = self.config.SPACING_TOOL_DIR
            if spacing_dir in sys.path:
                sys.path.remove(spacing_dir)
            sys.path.insert(0, spacing_dir)

            try:
                # 如果已经导入了错误的 evaluate 模块，需要先删除
                if 'evaluate' in sys.modules:
                    del sys.modules['evaluate']
                if 'spacing_evaluator' in sys.modules:
                    del sys.modules['spacing_evaluator']

                from spacing_evaluator import SpacingEvaluator

                self._evaluator = SpacingEvaluator(
                    checkpoint_path=self.config.SPACING_MODEL_CHECKPOINT
                )
                print("  [Spacing] Spacing模型加载完成")
            finally:
                # 恢复原始 sys.path
                sys.path[:] = original_path
                # 确保 spacing_dir 仍在 path 中
                if spacing_dir not in sys.path:
                    sys.path.append(spacing_dir)

    def predict_single(self, image_path: str, image_id: str) -> Dict[str, Any]:
        """
        预测单张图像的spacing

        Args:
            image_path: 图像路径
            image_id: 图像ID

        Returns:
            预测结果字典
        """
        self._load_evaluator()

        try:
            # 预测spacing
            spacing_x, spacing_y = self._evaluator.predict(image_path)

            return {
                'success': True,
                'image_id': image_id,
                'image_path': image_path,
                'spacing_x_mm': float(spacing_x),
                'spacing_y_mm': float(spacing_y),
                'unit': 'mm/pixel',
                'message': f'Spacing预测完成: x={spacing_x:.4f}, y={spacing_y:.4f} mm/pixel'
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
        批量执行Spacing预测

        Args:
            items: 每个item包含 {'image_path': str, 'image_id': str}

        Returns:
            预测结果列表
        """
        if not items:
            return []

        print(f"\n[Spacing预测] 开始预测 {len(items)} 张图像...")

        results = []

        for i, item in enumerate(items):
            image_path = item['image_path']
            image_id = item.get('image_id', f'image_{i:03d}')

            result = self.predict_single(image_path, image_id)
            results.append(result)

            if result['success']:
                print(f"  [{i+1}/{len(items)}] {image_id}: "
                      f"x={result['spacing_x_mm']:.4f}, y={result['spacing_y_mm']:.4f} mm/pixel")
            else:
                print(f"  [{i+1}/{len(items)}] {image_id}: 预测失败 - {result.get('error')}")

        # 清理CUDA缓存
        self.cleanup_cuda()

        success_count = sum(1 for r in results if r['success'])
        print(f"\n[Spacing预测] 完成: {success_count}/{len(items)} 成功")

        return results

    def get_tool_description(self) -> Dict[str, Any]:
        """获取工具描述"""
        return {
            'name': self.name,
            'description': self.description,
            'input': {
                'image_path': '图像路径',
                'image_id': '图像ID'
            },
            'output': {
                'spacing_x_mm': 'X方向像素间距(mm/pixel)',
                'spacing_y_mm': 'Y方向像素间距(mm/pixel)',
                'unit': '单位标识'
            }
        }


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试Spacing预测")
    parser.add_argument("--image", required=True, help="图像路径")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import ToolConfig

    config = ToolConfig.from_json(args.config)
    tool = SpacingPredictTool(config)

    results = tool.execute_batch([{
        'image_path': args.image,
        'image_id': 'test_001'
    }])

    print("\n预测结果:")
    for r in results:
        print(f"  成功: {r['success']}")
        if r['success']:
            print(f"  Spacing X: {r['spacing_x_mm']:.4f} mm/pixel")
            print(f"  Spacing Y: {r['spacing_y_mm']:.4f} mm/pixel")
