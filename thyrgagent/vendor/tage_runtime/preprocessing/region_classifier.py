"""
区域分类工具 (AutoGluon MultiModalPredictor 版本)
对甲状腺超声图像进行解剖位置分类
"""
import os
import sys
import torch
import pandas as pd
from typing import List, Dict, Any, Union


# 区域代码映射
REGION_CODES = ['NK', 'LL', 'LR', 'ML', 'MR', 'M']

REGION_DESCRIPTIONS = {
    'NK': "颈部区域 (Cervical Region)",
    'LL': "侧切左叶-下视角 (Lateral-section Left Lobe)",
    'LR': "侧切右叶-下视角 (Lateral-section Right Lobe)",
    'ML': "正切左叶 (Transverse Left Lobe)",
    'MR': "正切右叶 (Transverse Right Lobe)",
    'M':  "双侧腺体同框或峡部-正切视角 (Bilateral Glands or Isthmus, Transverse View)"
}


class RegionClassifier:
    """区域分类器 - 使用 AutoGluon MultiModalPredictor"""

    def __init__(self, config):
        """
        初始化区域分类器

        Args:
            config: ToolConfig配置对象
        """
        self.config = config
        self._predictor = None
        self._class_labels = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def _load_predictor(self):
        """延迟加载 AutoGluon 区域分类模型"""
        if self._predictor is None:
            print("  [Region] 加载 AutoGluon 区域分类模型...")

            from autogluon.multimodal import MultiModalPredictor

            model_path = self.config.REGION_AUTOGLUON_PATH
            self._predictor = MultiModalPredictor.load(model_path)
            self._class_labels = list(self._predictor.class_labels)

            print(f"  [Region] AutoGluon 模型加载完成, 类别: {self._class_labels}")

    def classify_single(self, image_path: str) -> Dict[str, Any]:
        """
        分类单张图像

        Args:
            image_path: 图像路径

        Returns:
            分类结果字典
        """
        self._load_predictor()

        try:
            # 创建单行 DataFrame
            df = pd.DataFrame({'image': [image_path]})

            # 预测
            pred_label = self._predictor.predict(df)[0]
            pred_proba_df = self._predictor.predict_proba(df)

            # 获取概率
            if isinstance(pred_proba_df, pd.DataFrame):
                probabilities = {col: float(pred_proba_df[col].iloc[0]) for col in pred_proba_df.columns}
            else:
                probabilities = {self._class_labels[i]: float(pred_proba_df[0, i])
                                for i in range(len(self._class_labels))}

            # 置信度为预测类别的概率
            confidence = probabilities.get(pred_label, 0.0)

            return {
                'success': True,
                'image_path': image_path,
                'region_code': pred_label,
                'region_description': REGION_DESCRIPTIONS.get(pred_label, "未知区域"),
                'confidence': confidence,
                'probabilities': probabilities
            }

        except Exception as e:
            return {
                'success': False,
                'image_path': image_path,
                'error': str(e)
            }

    def classify_batch(self, image_paths: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        批量分类图像

        Args:
            image_paths: 图像路径列表

        Returns:
            以image_path为key的结果字典
        """
        print(f"\n[区域分类] 开始分类 {len(image_paths)} 张图像...")
        self._load_predictor()

        results = {}
        region_counts = {code: 0 for code in REGION_CODES}

        try:
            # 批量预测
            df = pd.DataFrame({'image': image_paths})
            pred_labels = self._predictor.predict(df)
            pred_proba_df = self._predictor.predict_proba(df)

            for i, image_path in enumerate(image_paths):
                pred_label = pred_labels.iloc[i] if hasattr(pred_labels, 'iloc') else pred_labels[i]

                # 获取概率
                if isinstance(pred_proba_df, pd.DataFrame):
                    probabilities = {col: float(pred_proba_df[col].iloc[i]) for col in pred_proba_df.columns}
                else:
                    probabilities = {self._class_labels[j]: float(pred_proba_df[i, j])
                                    for j in range(len(self._class_labels))}

                confidence = probabilities.get(pred_label, 0.0)

                results[image_path] = {
                    'success': True,
                    'image_path': image_path,
                    'region_code': pred_label,
                    'region_description': REGION_DESCRIPTIONS.get(pred_label, "未知区域"),
                    'confidence': confidence,
                    'probabilities': probabilities
                }

                region_counts[pred_label] = region_counts.get(pred_label, 0) + 1
                print(f"  [{i+1}/{len(image_paths)}] {os.path.basename(image_path)}: "
                      f"{pred_label} ({confidence:.2%})")

        except Exception as e:
            # 如果批量失败，回退到逐个处理
            print(f"  批量推理失败: {e}, 回退到逐个处理...")
            for i, image_path in enumerate(image_paths):
                result = self.classify_single(image_path)
                results[image_path] = result

                if result['success']:
                    code = result['region_code']
                    region_counts[code] = region_counts.get(code, 0) + 1
                    print(f"  [{i+1}/{len(image_paths)}] {os.path.basename(image_path)}: "
                          f"{code} ({result['confidence']:.2%})")
                else:
                    print(f"  [{i+1}/{len(image_paths)}] {os.path.basename(image_path)}: "
                          f"失败 - {result.get('error')}")

        # 清理CUDA缓存
        self._cleanup_cuda()

        # 统计信息
        print(f"\n[区域分类] 完成。区域分布:")
        for code, count in region_counts.items():
            if count > 0:
                print(f"  {code}: {count} 张")

        return results

    def _cleanup_cuda(self):
        """清理CUDA缓存"""
        import gc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

    @staticmethod
    def get_region_description(code: str) -> str:
        """获取区域代码的描述"""
        return REGION_DESCRIPTIONS.get(code, "未知区域")

    @staticmethod
    def get_lobe_from_code(code: str) -> str:
        """从区域代码获取叶别"""
        lobe_map = {
            'LL': 'left', 'ML': 'left',
            'LR': 'right', 'MR': 'right',
            'M': 'bilateral',
            'NK': 'neck'
        }
        return lobe_map.get(code, 'unknown')


if __name__ == "__main__":
    # 测试代码
    import argparse

    parser = argparse.ArgumentParser(description="测试区域分类")
    parser.add_argument("--image-dir", required=True, help="图像目录")
    parser.add_argument("--config", default="./agent_config.json", help="配置文件")
    args = parser.parse_args()

    # 加载配置
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import ToolConfig
    config = ToolConfig.from_json(args.config)

    # 获取图像列表
    extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = []
    for f in os.listdir(args.image_dir):
        if any(f.lower().endswith(ext) for ext in extensions):
            image_paths.append(os.path.join(args.image_dir, f))

    # 分类
    classifier = RegionClassifier(config)
    results = classifier.classify_batch(sorted(image_paths))
