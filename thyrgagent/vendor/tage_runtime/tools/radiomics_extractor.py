"""
Radiomics特征提取工具
根据结节掩码计算影像组学特征
"""
import os
import sys
from typing import List, Dict, Any

from tools.base_tool import BatchTool


class RadiomicsExtractorTool(BatchTool):
    """Radiomics特征提取工具 - 批量提取结节的影像组学特征"""

    def __init__(self, config):
        """
        初始化Radiomics提取工具

        Args:
            config: ToolConfig配置对象
        """
        super().__init__(
            name="radiomics_extractor",
            description="根据结节掩码提取影像组学特征，包括形状特征和纹理特征"
        )
        self.config = config
        self._extractor_class = None

    def _load_extractor(self):
        """延迟加载Radiomics提取器"""
        if self._extractor_class is None:
            print("  [Radiomics] 加载Radiomics提取器...")

            if self.config.RADIOMICS_TOOL_DIR not in sys.path:
                sys.path.insert(0, self.config.RADIOMICS_TOOL_DIR)

            from radiomics_extractor import RadiomicsExtractor
            self._extractor_class = RadiomicsExtractor

            print("  [Radiomics] Radiomics提取器加载完成")

    def extract_single(self, image_path: str, mask_path: str, image_id: str) -> Dict[str, Any]:
        """
        提取单张图像的Radiomics特征

        Args:
            image_path: 图像路径
            mask_path: 掩码路径
            image_id: 图像ID

        Returns:
            特征提取结果字典
        """
        self._load_extractor()

        try:
            if not os.path.exists(mask_path):
                return {
                    'success': False,
                    'image_id': image_id,
                    'error': f'掩码文件不存在: {mask_path}'
                }

            # 创建提取器并提取特征
            extractor = self._extractor_class()
            features_dict = extractor.extract_features(image_path, mask_path)

            return {
                'success': True,
                'image_id': image_id,
                'image_path': image_path,
                'mask_path': mask_path,
                'shape_features': features_dict['shape_features'],
                'texture_features': features_dict['texture_features'],
                'num_features': len(features_dict['shape_features']) + len(features_dict['texture_features']),
                'message': f"提取到 {len(features_dict['shape_features'])} 个形状特征, "
                          f"{len(features_dict['texture_features'])} 个纹理特征"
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
        批量执行Radiomics特征提取

        Args:
            items: 每个item包含 {'image_path': str, 'mask_path': str, 'image_id': str}

        Returns:
            提取结果列表
        """
        if not items:
            return []

        print(f"\n[Radiomics] 开始提取 {len(items)} 张图像的特征...")

        results = []

        for i, item in enumerate(items):
            image_path = item['image_path']
            mask_path = item['mask_path']
            image_id = item.get('image_id', f'image_{i:03d}')

            result = self.extract_single(image_path, mask_path, image_id)
            results.append(result)

            if result['success']:
                print(f"  [{i+1}/{len(items)}] {image_id}: 提取 {result['num_features']} 个特征")
            else:
                print(f"  [{i+1}/{len(items)}] {image_id}: 提取失败 - {result.get('error')}")

        # 清理CUDA缓存
        self.cleanup_cuda()

        success_count = sum(1 for r in results if r['success'])
        print(f"\n[Radiomics] 完成: {success_count}/{len(items)} 成功")

        return results

    def get_tool_description(self) -> Dict[str, Any]:
        """获取工具描述"""
        return {
            'name': self.name,
            'description': self.description,
            'input': {
                'image_path': '图像路径',
                'mask_path': '分割掩码路径(由nodule_segment返回)',
                'image_id': '图像ID'
            },
            'output': {
                'shape_features': '形状特征字典',
                'texture_features': '纹理特征字典',
                'num_features': '总特征数量'
            }
        }


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试Radiomics特征提取")
    parser.add_argument("--image", required=True, help="图像路径")
    parser.add_argument("--mask", required=True, help="掩码路径")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import ToolConfig

    config = ToolConfig.from_json(args.config)
    tool = RadiomicsExtractorTool(config)

    results = tool.execute_batch([{
        'image_path': args.image,
        'mask_path': args.mask,
        'image_id': 'test_001'
    }])

    print("\n提取结果:")
    for r in results:
        print(f"  成功: {r['success']}")
        if r['success']:
            print(f"  特征数量: {r['num_features']}")
