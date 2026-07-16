"""
结节TIRADS分类工具
使用新的NoduleClassfier进行多任务分类
"""
import os
import sys
from typing import List, Dict, Any

from tools.base_tool import BatchTool


class NoduleClassifierTool(BatchTool):
    """
    结节TIRADS分类工具 - 使用新的NoduleClassfier

    输入: 图像 + 掩码
    输出: 6个TIRADS特征的分类结果
    """

    def __init__(self, config):
        """
        初始化结节分类工具

        Args:
            config: ToolConfig配置对象
        """
        super().__init__(
            name="nodule_classifier",
            description="分析结节的TIRADS特征，包括边缘、形态、回声强度、成分、囊性成分、回声灶"
        )
        self.config = config
        self._inferencer = None

    def _load_inferencer(self):
        """延迟加载分类推理器"""
        if self._inferencer is None:
            print("  [Classifier] 加载NoduleClassifier模型...")

            import importlib
            import importlib.util

            original_sys_path = sys.path.copy()

            # 1) 备份当前已加载的 config / inference（避免缓存污染）
            original_config_mod = sys.modules.get("config", None)

            try:
                # 2) 把分类器目录放到最前（保证 inference 能从这里找到）
                cls_dir = self.config.NODULE_CLASSIFIER_DIR
                if cls_dir not in sys.path:
                    sys.path.insert(0, cls_dir)

                # 3) 关键：把 "config" 模块名临时指向 NoduleClassfier/config.py
                cls_config_path = os.path.join(cls_dir, "config.py")
                spec = importlib.util.spec_from_file_location("config", cls_config_path)
                cls_config_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(cls_config_mod)

                sys.modules["config"] = cls_config_mod  # <- 核心修复

                # 4) 为了保险，确保 inference 也不会复用旧缓存
                sys.modules.pop("inference", None)

                from inference import ThyroidClassifierInference

                self._inferencer = ThyroidClassifierInference(
                    checkpoint_path=self.config.NODULE_CLASSIFIER_CHECKPOINT,
                    device="cuda",
                    use_roi=self.config.NODULE_CLASSIFIER_USE_ROI,
                    use_echo_diff=self.config.NODULE_CLASSIFIER_USE_ECHO_DIFF,
                    use_edge_mosaic=self.config.NODULE_CLASSIFIER_USE_EDGE_MOSAIC,
                )

                print("  [Classifier] NoduleClassifier模型加载完成")

            finally:
                # 5) 恢复 sys.path
                sys.path = original_sys_path

                # 6) 恢复原来的 config（避免影响主工程其他地方）
                if original_config_mod is not None:
                    sys.modules["config"] = original_config_mod
                else:
                    sys.modules.pop("config", None)

    def classify_single(self, image_path: str, mask_path: str, image_id: str) -> Dict[str, Any]:
        """
        分类单个结节

        Args:
            image_path: 图像路径
            mask_path: 掩码路径
            image_id: 图像ID

        Returns:
            分类结果字典
        """
        self._load_inferencer()

        try:
            if not os.path.exists(mask_path):
                return {
                    'success': False,
                    'image_id': image_id,
                    'error': f'掩码文件不存在: {mask_path}'
                }

            # 执行推理
            results = self._inferencer.predict(image_path, mask_path)

            # 格式化结果
            formatted_results = {}
            for task_name, task_result in results.items():
                formatted_results[task_name] = {
                    'class_name': task_result['class_name'],
                    'confidence': task_result['confidence'],
                    'probabilities': task_result['probabilities']
                }

            return {
                'success': True,
                'image_id': image_id,
                'image_path': image_path,
                'mask_path': mask_path,
                'classifications': formatted_results,
                'message': '结节TIRADS特征分类完成'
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
        批量执行结节分类

        Args:
            items: 每个item包含 {'image_path': str, 'mask_path': str, 'image_id': str}

        Returns:
            分类结果列表
        """
        if not items:
            return []

        print(f"\n[结节分类] 开始分类 {len(items)} 个结节...")

        results = []

        for i, item in enumerate(items):
            image_path = item['image_path']
            mask_path = item['mask_path']
            image_id = item.get('image_id', f'image_{i:03d}')

            result = self.classify_single(image_path, mask_path, image_id)
            results.append(result)

            if result['success']:
                # 打印主要分类结果
                classifications = result['classifications']
                summary = []
                for task, info in classifications.items():
                    summary.append(f"{task}:{info['class_name']}")
                print(f"  [{i+1}/{len(items)}] {image_id}: {', '.join(summary[:3])}...")
            else:
                print(f"  [{i+1}/{len(items)}] {image_id}: 分类失败 - {result.get('error')}")

        # 清理CUDA缓存
        self.cleanup_cuda()

        success_count = sum(1 for r in results if r['success'])
        print(f"\n[结节分类] 完成: {success_count}/{len(items)} 成功")

        return results

    def format_classification_report(self, classification_result: Dict[str, Any]) -> str:
        """
        格式化分类结果为可读报告

        Args:
            classification_result: classify_single的返回结果

        Returns:
            格式化的报告字符串
        """
        if not classification_result.get('success'):
            return f"分类失败: {classification_result.get('error')}"

        classifications = classification_result['classifications']
        lines = ["结节TIRADS特征分析:"]

        # 特征名称映射 (与NoduleClassfier/config.py的TASK_NAMES对应)
        task_names_cn = {
            'margin': '边缘',
            'shape': '形态',
            'echogenicity': '回声强度',
            'composition': '成分',
            'cystic_component': '囊性成分',
            'echogenic_foci': '回声灶'
        }

        for task_name, info in classifications.items():
            cn_name = task_names_cn.get(task_name, task_name)
            lines.append(f"  {cn_name}: {info['class_name']} (置信度: {info['confidence']:.2%})")

        return '\n'.join(lines)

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
                'classifications': {
                    'margin': '边缘(smooth/ill_defined)',
                    'shape': '形态(regular/irregular)',
                    'echogenicity': '回声强度(anechoic/hyper_or_isoechoic/hypoechoic)',
                    'composition': '成分(cystic_or_almost_cystic/mixed_cystic_solid/solid_or_almost_solid)',
                    'cystic_component': '囊性成分(absent/present)',
                    'echogenic_foci': '回声灶(none/comet_tail_artifact/macro_rim_calcifications/punctate_echogenic_foci)'
                }
            }
        }


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试结节分类")
    parser.add_argument("--image", required=True, help="图像路径")
    parser.add_argument("--mask", required=True, help="掩码路径")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件")
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import ToolConfig

    config = ToolConfig.from_json(args.config)
    tool = NoduleClassifierTool(config)

    results = tool.execute_batch([{
        'image_path': args.image,
        'mask_path': args.mask,
        'image_id': 'test_001'
    }])

    print("\n分类结果:")
    for r in results:
        if r['success']:
            print(tool.format_classification_report(r))
